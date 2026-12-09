"""Tests for ``drivers.summarize_metrics`` (P21a, task 086)."""

import json
import logging

import pytest

from drivers import summarize_metrics as sm
from presentation import metrics


def _write_reports(tmp_path, version="v1"):
    """Write the five synthetic source reports to ``tmp_path/<v>/``.

    Args:
        tmp_path: The pytest temporary directory.
        version: The version subdirectory name.

    Returns:
        A dict mapping each source-report filename to its synthetic
        report dict (the same dicts later passed to
        :func:`metrics.build_metrics_summary`).

    Raises:
        OSError: If a file cannot be written.
    """
    reports = {
        "eval_report_ordinal_logit_temperature.json": {
            "n_eval": 35,
            "mean_rps": 0.12,
            "mean_log_loss": 0.45,
            "marginal_binary_accuracy": 0.71,
        },
        "eval_report_four_way_baseline.json": {
            "n_eval": 35,
            "mean_rps": 0.13,
            "mean_log_loss": 0.48,
            "marginal_binary_accuracy": 0.68,
        },
        "series_evaluation_report.json": {
            "veto_marginalized_series": {
                "Bo3": {
                    "n_eval": 15,
                    "mean_rps": 0.20,
                    "mean_log_loss": 0.55,
                    "marginal_binary_accuracy": 0.60,
                },
            },
            "flat_series_baseline": {
                "Bo3": {
                    "n_eval": 15,
                    "mean_rps": 0.22,
                    "mean_log_loss": 0.58,
                    "marginal_binary_accuracy": 0.53,
                },
            },
            "n_samples": 50,
            "seed": 2026,
        },
        "conditional_logit_ban_evaluation_report.json": {
            "conditional_logit_ban": {
                "n_steps": 20,
                "mean_cross_entropy": 1.2,
                "top1_accuracy": 0.5,
                "top3_accuracy": 0.8,
            },
            "baseline": {
                "mean_cross_entropy": 1.5,
                "top1_accuracy": 0.4,
                "top3_accuracy": 0.7,
            },
        },
        "conditional_logit_pick_evaluation_report.json": {
            "conditional_logit_pick": {
                "n_steps": 18,
                "mean_cross_entropy": 1.1,
                "top1_accuracy": 0.55,
                "top3_accuracy": 0.85,
            },
            "baseline": {
                "mean_cross_entropy": 1.4,
                "top1_accuracy": 0.45,
                "top3_accuracy": 0.75,
            },
        },
    }
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    for filename, report in reports.items():
        (version_dir / filename).write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return reports


def test_main_writes_summary_matching_builder(tmp_path, monkeypatch):
    # The written file equals build_metrics_summary's output with the
    # monkeypatched summarized_at and the soft "unstamped" model version.
    reports = _write_reports(tmp_path)
    monkeypatch.setattr(sm, "_utc_now_iso", lambda: "2026-09-15T00:00:00")

    code = sm.main(["--output-dir", str(tmp_path), "--version", "v1"])
    assert code == 0

    path = tmp_path / "v1" / metrics.SUMMARY_FILENAME
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    written = json.loads(text)
    assert written == metrics.build_metrics_summary(
        reports,
        dataset_version="v1",
        model_version="unstamped",
        summarized_at="2026-09-15T00:00:00",
    )
    # The repo serialization convention: sort_keys + 2-space indent.
    assert text == json.dumps(written, indent=2, sort_keys=True) + "\n"


def test_main_missing_report_names_producing_driver(tmp_path):
    _write_reports(tmp_path)
    (tmp_path / "v1" / "series_evaluation_report.json").unlink()
    with pytest.raises(FileNotFoundError, match="evaluate_series"):
        sm.main(["--output-dir", str(tmp_path), "--version", "v1"])


def test_main_returns_zero_and_logs_summary(tmp_path, caplog):
    _write_reports(tmp_path)
    caplog.set_level(logging.INFO)
    code = sm.main(["--output-dir", str(tmp_path), "--version", "v1"])
    assert code == 0
    assert "wrote" in caplog.text
