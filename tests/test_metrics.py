"""Tests for ``presentation.metrics`` (P21a, task 086).

Every test uses synthetic, hand-computed report dicts; no evaluation
driver or materialised table is involved.
"""

import json
import math

import pytest

from presentation import metrics


def _make_reports(*, series_n=15, accuracy=0.6):
    """Build the five synthetic source reports with known values.

    Args:
        series_n: The Bo3 series ``n_eval`` (and the flat-baseline
            group's ``n_eval``).
        accuracy: The two-stage arm's ``marginal_binary_accuracy``, so
            the hand-computed ``match_accuracy_se`` is
            ``sqrt(accuracy * (1 - accuracy) / series_n)``.

    Returns:
        A dict mapping each of :data:`metrics.SOURCE_REPORTS` to its
        synthetic report dict.

    Raises:
        Nothing.
    """
    return {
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
                    "n_eval": series_n,
                    "mean_rps": 0.20,
                    "mean_log_loss": 0.55,
                    "marginal_binary_accuracy": accuracy,
                },
            },
            "flat_series_baseline": {
                "Bo3": {
                    "n_eval": series_n,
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


def _build(reports=None, **kwargs):
    """Run :func:`metrics.build_metrics_summary` with fixed provenance.

    Args:
        reports: The source reports dict (defaults to
            :func:`_make_reports`).
        **kwargs: Overrides for the provenance keyword arguments.

    Returns:
        The built summary dict.

    Raises:
        Anything :func:`metrics.build_metrics_summary` raises.
    """
    base = {
        "dataset_version": "v1",
        "model_version": "abc1234",
        "summarized_at": "2026-09-15T00:00:00",
    }
    base.update(kwargs)
    return metrics.build_metrics_summary(
        reports if reports is not None else _make_reports(), **base
    )


# --- exact output -------------------------------------------------------


def test_build_metrics_summary_exact_output():
    summary = _build()
    assert summary["schema_version"] == 1
    assert summary["dataset_version"] == "v1"
    assert summary["model_version"] == "abc1234"
    assert summary["summarized_at"] == "2026-09-15T00:00:00"
    assert summary["source_reports"] == list(metrics.SOURCE_REPORTS)
    assert "map_model_form" not in summary

    assert summary["per_map"]["n_eval"] == 35
    assert summary["per_map"]["model"] == {
        "mean_rps": 0.12,
        "mean_log_loss": 0.45,
        "marginal_binary_accuracy": 0.71,
    }
    assert summary["per_map"]["baseline"] == {
        "mean_rps": 0.13,
        "mean_log_loss": 0.48,
        "marginal_binary_accuracy": 0.68,
    }

    assert summary["series"]["n_eval"] == 15
    assert summary["series"]["two_stage"] == {
        "mean_rps": 0.20,
        "mean_log_loss": 0.55,
        "marginal_binary_accuracy": 0.6,
    }
    assert summary["series"]["flat_baseline"]["mean_rps"] == 0.22
    assert summary["series"]["n_samples"] == 50
    assert summary["series"]["seed"] == 2026
    assert summary["series"]["match_accuracy_se"] == pytest.approx(
        math.sqrt(0.6 * 0.4 / 15)
    )

    assert summary["veto"]["ban"]["n_steps"] == 20
    assert summary["veto"]["ban"]["model"]["mean_cross_entropy"] == 1.2
    assert summary["veto"]["ban"]["baseline"]["top1_accuracy"] == 0.4
    assert summary["veto"]["pick"]["n_steps"] == 18
    assert summary["veto"]["pick"]["model"]["top3_accuracy"] == 0.85


# --- missing key paths --------------------------------------------------


@pytest.mark.parametrize(
    "filename,path",
    [
        ("eval_report_ordinal_logit_temperature.json", ("n_eval",)),
        ("eval_report_ordinal_logit_temperature.json", ("mean_rps",)),
        ("eval_report_four_way_baseline.json", ("marginal_binary_accuracy",)),
        (
            "series_evaluation_report.json",
            ("veto_marginalized_series", "Bo3", "mean_rps"),
        ),
        ("series_evaluation_report.json", ("n_samples",)),
        ("conditional_logit_ban_evaluation_report.json",
         ("conditional_logit_ban", "top1_accuracy")),
        ("conditional_logit_pick_evaluation_report.json",
         ("baseline", "mean_cross_entropy")),
    ],
)
def test_missing_key_raises_keyerror_with_dotted_path(filename, path):
    reports = _make_reports()
    del_node = reports[filename]
    for key in path[:-1]:
        del_node = del_node[key]
    del del_node[path[-1]]
    with pytest.raises(KeyError) as excinfo:
        _build(reports)
    assert ".".join((filename, *path)) in str(excinfo.value)


def test_missing_bo3_group_raises():
    # A Bo5-only series report must not silently fall back to Bo5.
    reports = _make_reports()
    series = reports["series_evaluation_report.json"]
    series["veto_marginalized_series"] = {
        "Bo5": series["veto_marginalized_series"]["Bo3"],
    }
    with pytest.raises(KeyError, match="Bo3"):
        _build(reports)


# --- malformed values ---------------------------------------------------


@pytest.mark.parametrize(
    "filename,path,value",
    [
        (
            "eval_report_ordinal_logit_temperature.json",
            ("mean_rps",),
            float("nan"),
        ),
        ("series_evaluation_report.json",
         ("veto_marginalized_series", "Bo3", "mean_log_loss"), "not-a-number"),
    ],
)
def test_non_numeric_or_nonfinite_raises_valueerror(filename, path, value):
    reports = _make_reports()
    node = reports[filename]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        _build(reports)


def test_bool_count_raises_valueerror():
    reports = _make_reports()
    reports["eval_report_ordinal_logit_temperature.json"]["n_eval"] = True
    with pytest.raises(ValueError, match="n_eval"):
        _build(reports)


# --- validate_metrics_summary ------------------------------------------


def test_validate_accepts_built_output():
    metrics.validate_metrics_summary(_build())


def test_validate_rejects_missing_top_level_key():
    summary = _build()
    del summary["series"]
    with pytest.raises(ValueError, match="series"):
        metrics.validate_metrics_summary(summary)


def test_validate_rejects_extra_top_level_key():
    summary = _build()
    summary["extra"] = 1
    with pytest.raises(ValueError, match="extra"):
        metrics.validate_metrics_summary(summary)


def test_validate_rejects_wrong_schema_version():
    summary = _build()
    summary["schema_version"] = 2
    with pytest.raises(ValueError, match="schema_version"):
        metrics.validate_metrics_summary(summary)


# --- load_metrics_summary ----------------------------------------------


def test_load_absent_returns_none(tmp_path):
    assert metrics.load_metrics_summary(tmp_path / "nope.json") is None


def test_load_invalid_json_raises_valueerror(tmp_path):
    path = tmp_path / "metrics_summary.json"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        metrics.load_metrics_summary(path)


def test_load_valid_round_trips(tmp_path):
    path = tmp_path / "metrics_summary.json"
    summary = _build()
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    assert metrics.load_metrics_summary(path) == summary


# --- finding 1/2: value validation and the n_eval edge case -----------


def _set_path(summary, path, value):
    """Set one nested key in ``summary`` to ``value`` and return it.

    Args:
        summary: The summary dict to mutate.
        path: The sequence of keys to the leaf.
        value: The replacement value.

    Returns:
        The same (mutated) summary dict.

    Raises:
        Nothing.
    """
    node = summary
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return summary


@pytest.mark.parametrize(
    "path,value",
    [
        (("per_map", "model", "mean_rps"), "x"),
        (("series", "match_accuracy_se"), None),
        (("series", "n_eval"), "15"),
        (("veto", "ban", "n_steps"), True),
    ],
)
def test_validate_rejects_malformed_leaf_values(tmp_path, path, value):
    # Each malformed leaf must make load_metrics_summary raise ValueError.
    summary = _set_path(_build(), path, value)
    path_file = tmp_path / "metrics_summary.json"
    path_file.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        metrics.load_metrics_summary(path_file)


def test_build_metrics_summary_zero_series_n_eval_raises_valueerror():
    # A series n_eval of 0 would divide by zero; require >= 1 instead.
    reports = _make_reports(series_n=0)
    with pytest.raises(ValueError, match="n_eval"):
        _build(reports)


# --- optional map_model_form provenance (task 133) ----------------------


def test_build_metrics_summary_carries_map_model_form_when_both_match():
    # Both reports carrying the same model-form name -> key present.
    reports = _make_reports()
    reports["eval_report_ordinal_logit_temperature.json"][
        "map_model_form"
    ] = "m48_sep_wide"
    reports["series_evaluation_report.json"][
        "map_model_form"
    ] = "m48_sep_wide"
    summary = _build(reports)
    assert summary["map_model_form"] == "m48_sep_wide"
    metrics.validate_metrics_summary(summary)


@pytest.mark.parametrize(
    "per_map_value,series_value",
    [
        ("m48_sep_wide", None),
        (None, "m48_sep_wide"),
        ("m48_sep_wide", "m48_other"),
        (123, 123),
        ("", ""),
    ],
)
def test_build_metrics_summary_rejects_bad_map_model_form(
    per_map_value, series_value
):
    # Present on one report, differing, or not a non-empty string must
    # raise ValueError naming the provenance key.
    reports = _make_reports()
    if per_map_value is not None:
        reports["eval_report_ordinal_logit_temperature.json"][
            "map_model_form"
        ] = per_map_value
    if series_value is not None:
        reports["series_evaluation_report.json"][
            "map_model_form"
        ] = series_value
    with pytest.raises(ValueError, match="map_model_form"):
        _build(reports)


def test_validate_accepts_map_model_form_string():
    # The validator accepts the optional non-empty string key.
    summary = _build()
    summary["map_model_form"] = "m48_sep_wide"
    metrics.validate_metrics_summary(summary)


@pytest.mark.parametrize("value", [None, 123, "", ["m48"]])
def test_validate_rejects_bad_map_model_form(value):
    # Any non-string or empty-string map_model_form is rejected.
    summary = _build()
    summary["map_model_form"] = value
    with pytest.raises(ValueError, match="map_model_form"):
        metrics.validate_metrics_summary(summary)


def test_validate_still_rejects_extra_key_with_map_model_form():
    # The optional key does not open the top-level key set.
    summary = _build()
    summary["map_model_form"] = "m48_sep_wide"
    summary["extra"] = 1
    with pytest.raises(ValueError, match="extra"):
        metrics.validate_metrics_summary(summary)
