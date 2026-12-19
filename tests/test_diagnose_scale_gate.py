"""Tests for the M50a scale-gate driver (drivers.diagnose_scale_gate)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import diagnose_scale_gate as driver
from evaluation import region_splits
from tests._shared import _real_v1_available
from utils import asof

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _world2026_available() -> bool:
    """Report whether the real world2026 tables exist on disk.

    Args:
        Nothing.

    Returns:
        ``True`` when
        ``data/world2026/matches.parquet`` exists under the repo root,
        else ``False``.

    Raises:
        Nothing.
    """
    return (
        _REPO_ROOT / "data" / "world2026" / "matches.parquet"
    ).exists()


def _synthetic_rolling_inputs():
    """Build synthetic rolling-granularity inputs over ten weeks.

    Args:
        Nothing.

    Returns:
        An ``(X, y, dates, match_ids, windows)`` 5-tuple: a ``(120, 13)``
        float design matrix, a ``(120,)`` int ordinal label vector, a
        string date Series spread daily from 2026-04-01, a match-id
        array, and three contiguous weekly windows starting 2026-06-01.

    Raises:
        Nothing.
    """
    rng = np.random.default_rng(7)
    n = 120
    X = rng.normal(size=(n, 13))
    y = rng.integers(0, 4, size=n)
    date_values = pd.date_range("2026-04-01", periods=n, freq="1D")
    dates = pd.Series(
        [value.strftime("%Y-%m-%d") for value in date_values]
    )
    match_ids = np.arange(n)
    start = pd.Timestamp("2026-06-01")
    windows = [
        region_splits.EvalWindow(
            index=k,
            start=start + pd.Timedelta(days=7 * k),
            end=start + pd.Timedelta(days=7 * (k + 1)),
            n_train_matches=0,
            n_eval_matches=0,
        )
        for k in range(3)
    ]
    return X, y, dates, match_ids, windows


def _make_arms(m21_gate, m22_gate, m21_other=None, m22_other=None):
    """Build an arms mapping for gate-decision tests.

    Args:
        m21_gate: M21 outcome for ``m48_sep_wide``.
        m22_gate: M22 outcome for ``m48_sep_wide``.
        m21_other: M21 outcome for ``v1_13``; defaults to ``m21_gate``.
        m22_other: M22 outcome for ``v1_13``; defaults to ``m22_gate``.

    Returns:
        A two-arm ``{"m48_sep_wide": ..., "v1_13": ...}`` dict with the
        minimal ``m21`` / ``m22`` outcome blocks gate_decision reads.

    Raises:
        Nothing.
    """
    other_m21 = m21_gate if m21_other is None else m21_other
    other_m22 = m22_gate if m22_other is None else m22_other
    return {
        "m48_sep_wide": {
            "m21": {"m21_outcome": m21_gate},
            "m22": {"m22_outcome": m22_gate},
        },
        "v1_13": {
            "m21": {"m21_outcome": other_m21},
            "m22": {"m22_outcome": other_m22},
        },
    }


def _reference_block():
    """Build a minimal v1 reference block matching the original verdicts.

    Args:
        Nothing.

    Returns:
        A dict with ``m21`` holding and ``m22`` viable outcomes.

    Raises:
        Nothing.
    """
    return {
        "m21": {"m21_outcome": "holds"},
        "m22": {"m22_outcome": "viable"},
    }


def test_parse_args_defaults():
    # Every default listed in plan step 4 must be exactly as specified.
    args = driver.parse_args([])
    assert args.version == "world2026"
    assert args.reference_version == "v1"
    assert args.output_dir == "data"
    assert (
        args.report_path == "data/world2026/scale_gate_report.json"
    )
    assert args.eval_start == "2026-04-13"
    assert args.eval_end is None
    assert args.refit_days == 7
    assert args.max_windows is None
    assert args.sign_bootstrap_draws == 200
    assert args.ll_bootstrap_draws == 1000
    assert args.seed == 114


def test_report_path_inside_reference_version_raises(tmp_path):
    # A report path inside <output-dir>/<reference-version>/ must raise
    # ValueError before any table load (no data exists in tmp_path).
    with pytest.raises(ValueError, match="reference-version"):
        driver.main(
            [
                "--report-path",
                str(tmp_path / "data" / "v1" / "x.json"),
                "--output-dir",
                str(tmp_path / "data"),
            ]
        )


def test_classify_m21_all_outcomes():
    # Each of the four outcomes is produced, in the D3 priority order:
    # holds first, then BIC over materiality, then materiality, then
    # non-material sign flips.
    holds = {
        "proportional_odds_verdict": "holds",
        "bic_favors_multinomial": False,
    }
    assert driver.classify_m21(holds, {"material_count": 1}) == "holds"
    bic = {
        "proportional_odds_verdict": "violated",
        "bic_favors_multinomial": True,
    }
    assert (
        driver.classify_m21(bic, {"material_count": 1})
        == "violated_bic"
    )
    violated = {
        "proportional_odds_verdict": "violated",
        "bic_favors_multinomial": False,
    }
    assert (
        driver.classify_m21(violated, {"material_count": 1})
        == "violated_material"
    )
    assert (
        driver.classify_m21(violated, {"material_count": 0})
        == "violated_not_material"
    )
    assert (
        driver.classify_m21(violated, None)
        == "violated_not_material"
    )


def test_gate_decision_implications():
    # holds + viable -> unblocked, ordinal_logit, stays_abandoned.
    gate = driver.gate_decision(
        _make_arms("holds", "viable"), _reference_block()
    )
    assert gate["m50b_unblocked"] is True
    assert gate["m50b_model_form"] == "ordinal_logit"
    assert gate["m23_status"] == "stays_abandoned"
    assert gate["gate_arm"] == "m48_sep_wide"
    assert gate["verdict_flipped"]["m21"]["m48_sep_wide"] is False
    assert gate["reference_matches_original"] is True
    # violated_material + viable -> blocked, undetermined, reopen.
    gate = driver.gate_decision(
        _make_arms("violated_material", "viable"),
        _reference_block(),
    )
    assert gate["m50b_unblocked"] is False
    assert gate["m50b_model_form"] == "undetermined"
    assert gate["m23_status"] == "reopen_candidate"
    assert gate["verdict_flipped"]["m21"]["m48_sep_wide"] is True
    # holds + costs_accuracy -> blocked with investigate_pipeline.
    gate = driver.gate_decision(
        _make_arms("holds", "costs_accuracy"), _reference_block()
    )
    assert gate["m50b_unblocked"] is False
    assert gate["m22_outcome"]["m48_sep_wide"] == "costs_accuracy"
    assert (
        gate["m22_action"]["m48_sep_wide"] == "investigate_pipeline"
    )
    # Arm disagreement: arms_agree False, gate still takes m48_sep_wide.
    gate = driver.gate_decision(
        _make_arms(
            "holds",
            "viable",
            m21_other="violated_material",
            m22_other="costs_accuracy",
        ),
        _reference_block(),
    )
    assert gate["arms_agree"]["m21"] is False
    assert gate["arms_agree"]["m22"] is False
    assert gate["m50b_unblocked"] is True
    assert gate["m50b_model_form"] == "ordinal_logit"
    assert gate["m23_status"] == "stays_abandoned"


def test_rolling_granularity_no_future_leakage():
    # Changing y for rows dated at or after window 1's start must leave
    # window 0's predictions bit-identical, and every window's
    # n_train_maps must equal the count of rows dated before its start.
    X, y, dates, match_ids, windows = _synthetic_rolling_inputs()
    predictions, per_window = driver.rolling_granularity_predictions(
        X, y, dates, match_ids, windows, None
    )
    date_values = asof.parse_date_column(dates).to_numpy()
    changed_y = y.copy()
    later = date_values >= windows[1].start.to_datetime64()
    changed_y[later] = (changed_y[later] + 1) % 4
    changed_predictions, _ = driver.rolling_granularity_predictions(
        X, changed_y, dates, match_ids, windows, None
    )
    window0 = predictions[predictions["window_index"] == 0]
    changed_window0 = changed_predictions[
        changed_predictions["window_index"] == 0
    ]
    assert len(window0) > 0
    pd.testing.assert_frame_equal(
        window0.reset_index(drop=True),
        changed_window0.reset_index(drop=True),
    )
    for info, window in zip(per_window, windows):
        expected = int((date_values < window.start).sum())
        assert info["n_train_maps"] == expected


def test_rolling_granularity_pooled_count():
    # The pooled row count equals the number of rows inside the
    # windows, and true_binary == (y >= 2).
    X, y, dates, match_ids, windows = _synthetic_rolling_inputs()
    predictions, _per_window = driver.rolling_granularity_predictions(
        X, y, dates, match_ids, windows, None
    )
    date_values = asof.parse_date_column(dates).to_numpy()
    expected = 0
    for window in windows:
        expected += int(
            (
                (date_values >= window.start.to_datetime64())
                & (date_values < window.end.to_datetime64())
            ).sum()
        )
    assert len(predictions) == expected
    row_index = predictions["row_index"].to_numpy(dtype=int)
    assert np.array_equal(
        predictions["true_binary"].to_numpy(dtype=int),
        (y[row_index] >= 2).astype(int),
    )


@pytest.mark.slow
@pytest.mark.skipif(
    not (_world2026_available() and _real_v1_available()),
    reason="world2026 or v1 data not present",
)
def test_main_real_data_smoke(tmp_path):
    # The real-data smoke run: top-level keys exist, the M21 widths and
    # reference parity anchors match the plan, and the gate keys exist.
    report_path = tmp_path / "r.json"
    rc = driver.main(
        [
            "--version",
            "world2026",
            "--reference-version",
            "v1",
            "--output-dir",
            str(_REPO_ROOT / "data"),
            "--report-path",
            str(report_path),
            "--max-windows",
            "2",
            "--sign-bootstrap-draws",
            "3",
            "--ll-bootstrap-draws",
            "50",
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for key in (
        "version",
        "reference_version",
        "corpus_note",
        "n_played_maps",
        "n_windows",
        "eval_start",
        "refit_days",
        "arms",
        "reference",
        "original",
        "gate",
        "caveats",
        "runtime_seconds",
    ):
        assert key in report
    wide = report["arms"]["m48_sep_wide"]
    v1_13 = report["arms"]["v1_13"]
    assert wide["m21"]["n_train"] == 1268
    assert wide["m21"]["k_ordinal"] == 17
    assert v1_13["m21"]["k_ordinal"] == 16
    reference = report["reference"]
    assert reference["m21"]["n_train"] == 217
    assert reference["m21"]["bic_ordinal"] == pytest.approx(
        541.7041868, abs=1e-4
    )
    assert reference["m21"]["proportional_odds_verdict"] == "holds"
    assert reference["m22"]["n_eval"] == 38
    assert reference["m22"]["log_loss_gap"] == pytest.approx(
        -0.0007037, abs=1e-5
    )
    for key in (
        "gate_arm",
        "m21_outcome",
        "m22_outcome",
        "verdict_flipped",
        "arms_agree",
        "m23_status",
        "m50b_model_form",
        "m50b_unblocked",
        "p35b_note",
    ):
        assert key in report["gate"]
