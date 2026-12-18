"""Tests for the M43.5a exponential-decay sample-weight helper.

Covers ``models._shared.decay_weights``: the exact half-life halving,
the ref-date row carrying the maximum weight, the ``inf`` all-ones
baseline, the mean-1 normalisation, and the validation errors (bad
half-life, null dates, a date after ``ref_date``).
"""

import math

import numpy as np
import pytest

from models._shared import decay_weights

_REF_DATE = "2026-01-11T00:00:00"


def test_weight_halves_at_exactly_one_half_life():
    # A row exactly one half-life older than ref_date must carry half
    # the raw weight of the ref-date row; mean-1 normalisation divides
    # both by the same mean, so the ratio is preserved.
    dates = np.asarray(
        [_REF_DATE, "2026-01-01T00:00:00"]  # 10 days older
    )
    weights = decay_weights(dates, _REF_DATE, half_life=10.0)
    assert weights[0] / weights[1] == pytest.approx(2.0)
    assert weights[0] > weights[1]


def test_ref_date_row_has_maximum_weight():
    # The most recent (ref-date) row has age 0 and therefore the largest
    # weight among the rows.
    dates = np.asarray(
        [
            "2026-01-05T00:00:00",
            _REF_DATE,
            "2026-01-01T00:00:00",
        ]
    )
    weights = decay_weights(dates, _REF_DATE, half_life=30.0)
    assert int(np.argmax(weights)) == 1
    assert weights[1] == pytest.approx(float(np.max(weights)))


def test_inf_half_life_returns_all_ones():
    # math.inf is the unweighted baseline: every row's age / inf == 0,
    # so every raw weight is 1.0 and mean-1 normalisation is the
    # identity.
    dates = np.asarray(
        ["2026-01-11T00:00:00", "2025-06-01T00:00:00", "2024-01-01T00:00:00"]
    )
    weights = decay_weights(dates, _REF_DATE, half_life=math.inf)
    assert weights.shape == (3,)
    assert np.all(weights == 1.0)


def test_weights_are_mean_one_normalised():
    # D2: the returned weights must sum to n (mean exactly 1.0), so the
    # weighted log-likelihood keeps the unweighted scale.
    dates = np.asarray(
        [
            _REF_DATE,
            "2026-01-06T00:00:00",
            "2025-12-11T00:00:00",
            "2025-09-01T00:00:00",
        ]
    )
    weights = decay_weights(dates, _REF_DATE, half_life=45.0)
    assert float(weights.mean()) == pytest.approx(1.0)
    assert weights.shape == (4,)
    assert np.all(weights > 0.0)


def test_rejects_non_positive_or_nan_half_life():
    # A non-positive, NaN, or bool half-life is a hard error (a
    # non-positive/NaN half-life would produce undefined or negative
    # ages; a bool is never an intended half-life).
    dates = np.asarray([_REF_DATE])
    for bad in (0.0, -5.0, float("nan"), True):
        with pytest.raises(ValueError, match="half_life"):
            decay_weights(dates, _REF_DATE, half_life=bad)


def test_rejects_null_dates():
    # A null date has no chronological position and must fail loudly
    # (propagated from utils.asof.parse_date_column).
    dates = np.asarray([_REF_DATE, None], dtype=object)
    with pytest.raises(ValueError, match="null"):
        decay_weights(dates, _REF_DATE, half_life=30.0)


def test_rejects_date_after_ref_date():
    # A row dated strictly after ref_date has negative age and would
    # produce a weight > 1 before normalisation; it is rejected rather
    # than silently over-weighting future data.
    dates = np.asarray([_REF_DATE, "2026-01-12T00:00:00"])
    with pytest.raises(ValueError, match="after"):
        decay_weights(dates, _REF_DATE, half_life=30.0)
