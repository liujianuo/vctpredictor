"""Tests for ``drivers.summarize_metrics`` (P21a, task 086)."""

import json
import logging

import pytest

from drivers import summarize_metrics as sm
from presentation import metrics


def _write_reports(tmp_path, version="v1", model_form=None):
    """Write the five synthetic source reports to ``tmp_path/<v>/``.

    Args:
        tmp_path: The pytest temporary directory.
        version: The version subdirectory name.
        model_form: When given, the optional ``map_model_form`` value
            written into both the per-map model report and the series
            report; ``None`` (the default) leaves the key absent.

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
    if model_form is not None:
        reports["eval_report_ordinal_logit_temperature.json"][
            "map_model_form"
        ] = model_form
        reports["series_evaluation_report.json"][
            "map_model_form"
        ] = model_form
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


def _write_sidecar(tmp_path, version, name):
    """Write a minimal valid ``model_form.json`` sidecar.

    Args:
        tmp_path: The pytest temporary directory holding the version
            subdirectory.
        version: The version subdirectory name.
        name: The model-form name recorded in ``model_form.name``.

    Returns:
        Nothing.

    Raises:
        OSError: If the sidecar cannot be written.
    """
    path = tmp_path / version / "model_form.json"
    path.write_text(
        json.dumps(
            {
                "artifact": "model_form",
                "schema": 1,
                "feature_names": [],
                "region_spec": {},
                "model_form": {"name": name},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def test_main_writes_matching_map_model_form_with_sidecar(
    tmp_path, monkeypatch
):
    # A sidecar and both reports carrying the same form name: the
    # summary is written with the key.
    _write_reports(tmp_path, model_form="m48_sep_wide")
    _write_sidecar(tmp_path, "v1", "m48_sep_wide")
    monkeypatch.setattr(sm, "_utc_now_iso", lambda: "2026-09-15T00:00:00")
    code = sm.main(["--output-dir", str(tmp_path), "--version", "v1"])
    assert code == 0
    written = json.loads(
        (tmp_path / "v1" / metrics.SUMMARY_FILENAME).read_text(
            encoding="utf-8"
        )
    )
    assert written["map_model_form"] == "m48_sep_wide"


def test_main_sidecar_without_summary_form_raises_and_writes_nothing(
    tmp_path,
):
    # Sidecar present but reports carry no form key -> ValueError naming
    # both, and no summary file is written.
    _write_reports(tmp_path)
    _write_sidecar(tmp_path, "v1", "m48_sep_wide")
    with pytest.raises(ValueError, match="None.*m48_sep_wide"):
        sm.main(["--output-dir", str(tmp_path), "--version", "v1"])
    assert not (tmp_path / "v1" / metrics.SUMMARY_FILENAME).exists()


def test_main_summary_form_without_sidecar_raises(tmp_path):
    # Reports carry a form key but there is no sidecar -> ValueError.
    _write_reports(tmp_path, model_form="m48_sep_wide")
    with pytest.raises(ValueError, match="m48_sep_wide.*None"):
        sm.main(["--output-dir", str(tmp_path), "--version", "v1"])
    assert not (tmp_path / "v1" / metrics.SUMMARY_FILENAME).exists()


def test_main_mismatched_model_form_raises_naming_both(tmp_path):
    # Sidecar and summary names differ -> ValueError naming both values.
    _write_reports(tmp_path, model_form="m48_other")
    _write_sidecar(tmp_path, "v1", "m48_sep_wide")
    with pytest.raises(ValueError, match="m48_other.*m48_sep_wide"):
        sm.main(["--output-dir", str(tmp_path), "--version", "v1"])
    assert not (tmp_path / "v1" / metrics.SUMMARY_FILENAME).exists()
