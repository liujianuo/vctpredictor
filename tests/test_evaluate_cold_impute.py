"""Fast synthetic tests for the task-160 cold-impute backtest driver.

Covers the driver's pure helpers without reading any gitignored data:
report-path validation, subset masks, the pooled bootstrap with
prefixed cluster ids, the C1 feature sanity check, and the
pre-registered decision helper ``decide`` (R1-R3, including ties).
"""

import numpy as np
import pandas as pd
import pytest

from drivers import evaluate_cold_impute as driver
from features import cold_impute
from models import _shared


def _policy():
    """Return a small ColdImputePolicy for the driver-helper tests.

    Args:
        Nothing.

    Returns:
        A :class:`features.cold_impute.ColdImputePolicy` with slopes for
        two imputed features.

    Raises:
        Nothing.
    """
    return cold_impute.ColdImputePolicy.from_mapping(
        {"map_win_rate_diff": 0.25, "first_blood_diff": -0.5}
    )


def test_resolve_report_path_refuses_model_suffix():
    # A path ending _model.json is refused; the default path is used
    # when report_path is None.
    with pytest.raises(ValueError, match="_model.json"):
        driver.resolve_report_path(
            "data/world/cold_impute_model.json", "data", "world"
        )
    default = driver.resolve_report_path(None, "data", "world_multi")
    assert default == (
        driver.Path("data")
        / "world_multi"
        / "cold_impute_evaluation_report.json"
    )
    explicit = driver.resolve_report_path(
        "out/report.json", "data", "world"
    )
    assert explicit == driver.Path("out/report.json")


def test_build_subset_masks_world_and_other():
    # C = non-zero delta; O = all rows; P and S3 come from the 143
    # definition on the world corpus and are empty elsewhere.
    promoted = driver.PROMOTED_KEYS[0]
    eval_rows = pd.DataFrame(
        [
            {"team1_id": promoted, "team2_id": "X",
             "match_id": "m1", "date": "2026-05-01T10:00:00"},
            {"team1_id": promoted, "team2_id": "Y",
             "match_id": "m2", "date": "2026-05-08T10:00:00"},
            {"team1_id": "A", "team2_id": "B",
             "match_id": "m3", "date": "2026-05-08T10:00:00"},
        ]
    )
    delta = np.array([80.0, 0.0, -20.0])
    masks = driver.build_subset_masks(eval_rows, "world", delta)
    assert masks["C"].tolist() == [True, False, True]
    assert masks["O"].tolist() == [True, True, True]
    assert masks["P"].tolist() == [True, True, False]
    assert masks["S3"].tolist() == [True, True, False]
    other = driver.build_subset_masks(
        eval_rows, "world_multi", delta
    )
    assert other["C"].tolist() == [True, False, True]
    assert other["O"].tolist() == [True, True, True]
    assert other["P"].tolist() == [False, False, False]
    assert other["S3"].tolist() == [False, False, False]
    with pytest.raises(ValueError, match="delta_eval"):
        driver.build_subset_masks(
            eval_rows, "world", np.array([1.0])
        )


def test_pooled_bootstrap_prefixes_clusters():
    # The same match_id in two corpora is two distinct clusters once
    # prefixed with the corpus version; the point is the mean C1 loss
    # difference over all pooled rows.
    self_rows = [
        {"match_id": "m1", "base": 1.0, "c1": 0.5},
        {"match_id": "m1", "base": 1.0, "c1": 0.7},
    ]
    other_rows = [
        {"match_id": "m1", "base": 1.2, "c1": 1.3},
        {"match_id": "m2", "base": 1.0, "c1": 0.9},
    ]
    result = driver.pooled_bootstrap(
        self_rows, "world", other_rows, "world_multi", 200, 2036
    )
    assert result["n_rows"] == 4
    assert result["n_clusters"] == 3
    assert result["n_matches"] == 3
    assert result["seed"] == 2036
    assert result["self_version"] == "world"
    assert result["other_version"] == "world_multi"
    base = np.array([1.0, 1.0, 1.2, 1.0])
    c1 = np.array([0.5, 0.7, 1.3, 0.9])
    assert result["point"] == pytest.approx(
        float(c1.mean() - base.mean()), abs=1e-12
    )
    assert result["se"] == pytest.approx(
        (result["ci95_high"] - result["ci95_low"])
        / (2.0 * 1.959964),
        abs=1e-12,
    )
    assert result["ci95_low"] <= result["point"] <= result["ci95_high"]
    assert 0.0 <= result["p_delta_lt_0"] <= 1.0
    with pytest.raises(ValueError, match="at least one"):
        driver.pooled_bootstrap(
            [], "world", [], "world_multi", 10, 2036
        )


def test_feature_sanity_check_passes_and_blocks_forbidden_diff():
    # apply_to_matrix on the base matrix passes; any non-imputed column
    # diff, any delta == 0 row diff, or a non-bit-exact C1 matrix
    # raises ValueError.
    names = list(_shared.FEATURE_NAMES)
    rng = np.random.default_rng(7)
    X_base = rng.normal(size=(4, len(names)))
    X_base[0, 3] = 0.0
    delta = np.array([50.0, -20.0, 0.0, 0.0])
    policy = _policy()
    X_c1 = cold_impute.apply_to_matrix(
        X_base, names, delta, policy
    )
    report = driver.feature_sanity_check(
        X_base, X_c1, names, delta, policy
    )
    assert report["n_rows"] == 4
    assert report["n_rows_changed"] == 2
    assert report["forbidden_column_diffs"] == []
    assert report["bit_exact_apply"] is True
    assert set(report["imputed_columns"]) == {
        "map_win_rate_diff",
        "first_blood_diff",
    }
    forbidden = X_c1.copy()
    forbidden[0, names.index("elo_differential")] += 1e-9
    with pytest.raises(ValueError, match="non-imputed"):
        driver.feature_sanity_check(
            X_base, forbidden, names, delta, policy
        )
    zero_row = X_c1.copy()
    zero_row[2, names.index("map_win_rate_diff")] += 0.01
    with pytest.raises(ValueError, match="delta == 0"):
        driver.feature_sanity_check(
            X_base, zero_row, names, delta, policy
        )
    off_by_one_ulp = X_c1.copy()
    index = names.index("map_win_rate_diff")
    off_by_one_ulp[0, index] = np.nextafter(
        off_by_one_ulp[0, index], np.inf
    )
    with pytest.raises(ValueError, match="bit-identical"):
        driver.feature_sanity_check(
            X_base, off_by_one_ulp, names, delta, policy
        )
    with pytest.raises(ValueError, match="shape"):
        driver.feature_sanity_check(
            X_base[:, :-1], X_c1, names, delta, policy
        )


def _boot(point, low, high, se=None):
    """Build a hand-made bootstrap dict for the decide tests.

    Args:
        point: The point delta.
        low: The CI95 lower bound.
        high: The CI95 upper bound.
        se: Optional explicit standard error (omitted when None).

    Returns:
        A dict with the bootstrap entry fields.

    Raises:
        Nothing.
    """
    entry = {
        "point": point,
        "mean": point,
        "ci95_low": low,
        "ci95_high": high,
        "p_delta_lt_0": 0.9,
    }
    if se is not None:
        entry["se"] = se
    return entry


def test_decide_adopts_when_all_rules_pass():
    # R1 < 0, all R2 CI lows <= 0, R3 within one SE -> adopt.
    result = driver.decide(
        pooled_c=_boot(-0.007, -0.012, -0.002),
        ew_c=_boot(-0.019, -0.033, -0.007),
        em_c=_boot(-0.002, -0.006, 0.001),
        ew_o=_boot(-0.0005, -0.001, -0.0002, se=0.0003),
        em_o=_boot(-0.0001, -0.0002, 0.0000, se=0.00007),
    )
    assert result["verdict"] == "adopt"
    assert result["r1"] is True
    assert result["r2"] is True
    assert result["r3"] is True
    assert result["strict_one_se"] is True


def test_decide_fails_r1_and_ties_to_base():
    # A non-negative pooled point (including an exact tie) fails R1.
    for point in (0.001, 0.0):
        result = driver.decide(
            pooled_c=_boot(point, -0.002, 0.004),
            ew_c=_boot(-0.019, -0.033, -0.007),
            em_c=_boot(-0.002, -0.006, 0.001),
            ew_o=_boot(-0.0005, -0.001, -0.0002, se=0.0003),
            em_o=_boot(-0.0001, -0.0002, 0.0000, se=0.00007),
        )
        assert result["verdict"] == "base"
        assert result["r1"] is False
        assert result["r2"] is True
        assert result["r3"] is True


def test_decide_fails_r2_any_corpus_ci_above_zero():
    # Any CI entirely above 0 on E-W C, E-M C, E-W O or E-M O fails R2.
    for label in ("ew_c", "em_c", "ew_o", "em_o"):
        kwargs = {
            "pooled_c": _boot(-0.007, -0.012, -0.002),
            "ew_c": _boot(-0.019, -0.033, -0.007),
            "em_c": _boot(-0.002, -0.006, 0.001),
            "ew_o": _boot(-0.0005, -0.001, -0.0002, se=0.0003),
            "em_o": _boot(-0.0001, -0.0002, 0.0000, se=0.00007),
        }
        kwargs[label] = _boot(0.001, 0.0001, 0.002)
        result = driver.decide(**kwargs)
        assert result["verdict"] == "base", label
        assert result["r2"] is False, label
        assert result["r2_checks"][label] is False, label
        assert result["r1"] is True, label


def test_decide_fails_r3_beyond_one_se_and_derives_se():
    # R3 is point <= one SE on E-W O and E-M O (SE derived from the CI
    # when absent); equality passes.
    tight = driver.decide(
        pooled_c=_boot(-0.007, -0.012, -0.002),
        ew_c=_boot(-0.019, -0.033, -0.007),
        em_c=_boot(-0.002, -0.006, 0.001),
        ew_o=_boot(0.0005, -0.0001, 0.0011, se=0.0003),
        em_o=_boot(-0.0001, -0.0002, 0.0000, se=0.00007),
    )
    assert tight["r3"] is False
    assert tight["r3_checks"]["ew_o"] is False
    assert tight["verdict"] == "base"
    equality = driver.decide(
        pooled_c=_boot(-0.007, -0.012, -0.002),
        ew_c=_boot(-0.019, -0.033, -0.007),
        em_c=_boot(-0.002, -0.006, 0.001),
        ew_o=_boot(0.0003, 0.0, 0.0006, se=0.0003),
        em_o=_boot(0.00007, 0.0, 0.00014, se=0.00007),
    )
    assert equality["r3"] is True
    assert equality["verdict"] == "adopt"
    derived = driver.decide(
        pooled_c=_boot(-0.007, -0.012, -0.002),
        ew_c=_boot(-0.019, -0.033, -0.007),
        em_c=_boot(-0.002, -0.006, 0.001),
        ew_o=_boot(0.0005, -0.0001, 0.0011),
        em_o=_boot(0.0002, -0.0001, 0.0005),
    )
    assert derived["r3"] is False
    assert derived["r3_checks"]["em_o"] is False
    with pytest.raises(ValueError, match="finite"):
        driver.decide(
            pooled_c=_boot(float("nan"), -0.012, -0.002),
            ew_c=_boot(-0.019, -0.033, -0.007),
            em_c=_boot(-0.002, -0.006, 0.001),
            ew_o=_boot(-0.0005, -0.001, -0.0002),
            em_o=_boot(-0.0001, -0.0002, 0.0000),
        )
