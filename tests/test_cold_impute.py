"""Unit tests for the cold-side strength imputation leaf module (task 160).

Covers policy validation and construction, the label-free slope fit,
side offsets, the batched/single-row application arithmetic (including
byte-identical ``delta == 0`` rows with a ``-0.0`` cell), the
``INITIAL_RATING`` mirror and the live-switch state.
"""

import numpy as np
import pytest

from features import cold_impute, elo
from models import _shared

_NAMES = ("elo_differential",) + cold_impute.COLD_IMPUTE_FEATURES


def _sample_matrix_and_delta():
    """Build a small design matrix with known imputed columns.

    Args:
        Nothing.

    Returns:
        A ``(X, names, delta)`` tuple: a ``(3, 7)`` float matrix in
        ``_NAMES`` order, the feature names and a per-row delta array
        whose first entry is ``0.0``.

    Raises:
        Nothing.
    """
    X = np.arange(21, dtype=float).reshape(3, 7)
    # Put a negative zero in an imputed column of the delta == 0 row.
    X[0, 1] = -0.0
    delta = np.array([0.0, 5.0, -2.0], dtype=float)
    return X, _NAMES, delta


def test_cold_impute_features_order():
    # Fixed canonical order from plan D2.
    assert cold_impute.COLD_IMPUTE_FEATURES == (
        "map_win_rate_diff",
        "acs_form_diff",
        "rating_form_diff",
        "attack_side_win_rate_diff",
        "signed_margin_diff",
        "first_blood_diff",
    )


def test_initial_rating_mirrors_elo():
    # The duplicated constant must equal features.elo.INITIAL_RATING.
    assert cold_impute.INITIAL_RATING == elo.INITIAL_RATING == 1500.0


def test_live_policy_uses_world_slopes():
    # After adoption the live switch is the frozen world-slope policy.
    assert cold_impute.LIVE_POLICY == cold_impute.ColdImputePolicy(
        slopes=cold_impute.WORLD_SLOPES
    )


def test_world_slopes_form_a_canonical_policy():
    # The frozen world slopes are a valid policy in canonical order.
    assert isinstance(cold_impute.WORLD_SLOPES, tuple)
    assert [name for name, _ in cold_impute.WORLD_SLOPES] == list(
        cold_impute.COLD_IMPUTE_FEATURES
    )
    policy = cold_impute.ColdImputePolicy(
        slopes=cold_impute.WORLD_SLOPES
    )
    assert policy.slopes == cold_impute.WORLD_SLOPES
    for name, slope in policy.slopes:
        assert isinstance(slope, float)
        assert np.isfinite(slope)
        assert slope != 0.0


def test_policy_valid_and_cache_key():
    # A canonical policy validates and its cache key carries the slopes.
    slopes = tuple(
        (name, float(i + 1))
        for i, name in enumerate(cold_impute.COLD_IMPUTE_FEATURES)
    )
    policy = cold_impute.ColdImputePolicy(slopes=slopes)
    assert policy.slopes == slopes
    assert policy.cache_key() == ("cold_impute", slopes)


def test_policy_from_mapping_canonical_order():
    # A mapping in reverse order still builds in canonical order.
    mapping = {
        "first_blood_diff": 3.0,
        "map_win_rate_diff": 1.0,
        "signed_margin_diff": 2.0,
    }
    policy = cold_impute.ColdImputePolicy.from_mapping(mapping)
    assert [name for name, _ in policy.slopes] == [
        "map_win_rate_diff",
        "signed_margin_diff",
        "first_blood_diff",
    ]
    assert dict(policy.slopes) == mapping


def test_policy_rejects_out_of_order():
    # Canonical order is enforced by the constructor.
    slopes = (
        ("signed_margin_diff", 1.0),
        ("map_win_rate_diff", 2.0),
    )
    with pytest.raises(ValueError, match="order"):
        cold_impute.ColdImputePolicy(slopes=slopes)


def test_policy_rejects_unknown_name():
    # Names outside COLD_IMPUTE_FEATURES are rejected.
    with pytest.raises(ValueError, match="unknown"):
        cold_impute.ColdImputePolicy(
            slopes=(("elo_differential", 1.0),)
        )
    with pytest.raises(ValueError, match="unknown"):
        cold_impute.ColdImputePolicy.from_mapping({"bogus": 1.0})


def test_policy_rejects_duplicate_name():
    # Duplicate names are rejected.
    slopes = (
        ("map_win_rate_diff", 1.0),
        ("map_win_rate_diff", 2.0),
    )
    with pytest.raises(ValueError, match="duplicate"):
        cold_impute.ColdImputePolicy(slopes=slopes)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_policy_rejects_bad_slope_values(bad):
    # Non-finite and bool slopes are rejected.
    with pytest.raises(ValueError, match="finite real"):
        cold_impute.ColdImputePolicy(
            slopes=(("map_win_rate_diff", bad),)
        )


def test_policy_rejects_non_tuple_and_bad_entry():
    # Non-tuple slopes and non-2-tuple entries are rejected.
    with pytest.raises(ValueError, match="must be a tuple"):
        cold_impute.ColdImputePolicy(
            slopes=[("map_win_rate_diff", 1.0)]
        )
    with pytest.raises(ValueError, match="2-tuples"):
        cold_impute.ColdImputePolicy(
            slopes=(("map_win_rate_diff", 1.0, 2.0),)
        )


def test_validate_policy():
    # None and a policy pass; any other object raises TypeError.
    assert cold_impute.validate_policy(None) is None
    policy = cold_impute.ColdImputePolicy(slopes=())
    assert cold_impute.validate_policy(policy) is policy
    with pytest.raises(TypeError):
        cold_impute.validate_policy("not-a-policy")


def test_fit_slopes_exact_on_hand_matrix():
    # x_j = s_j * e on both rows gives exact slopes s_j.
    e = np.array([10.0, -10.0], dtype=float)
    truth = {
        name: float(i + 1) * 0.5
        for i, name in enumerate(cold_impute.COLD_IMPUTE_FEATURES)
    }
    X = np.zeros((2, len(_NAMES)), dtype=float)
    X[:, 0] = e
    for column, name in enumerate(cold_impute.COLD_IMPUTE_FEATURES, start=1):
        X[:, column] = truth[name] * e
    policy = cold_impute.fit_slopes(
        X, _NAMES, np.array([True, True], dtype=bool)
    )
    assert [name for name, _ in policy.slopes] == list(
        cold_impute.COLD_IMPUTE_FEATURES
    )
    for name, slope in policy.slopes:
        assert slope == pytest.approx(truth[name], abs=1e-12)


def test_fit_slopes_uses_only_masked_rows():
    # An extreme unmasked row must not influence the fit.
    e = np.array([1.0, 2.0, 1000.0], dtype=float)
    X = np.zeros((3, len(_NAMES)), dtype=float)
    X[:, 0] = e
    for column in range(1, len(_NAMES)):
        X[:, column] = 2.0 * e
    X[2, 1] = 1e6
    policy = cold_impute.fit_slopes(
        X, _NAMES, np.array([True, True, False], dtype=bool)
    )
    slopes = dict(policy.slopes)
    assert slopes["map_win_rate_diff"] == pytest.approx(2.0, abs=1e-12)


def test_fit_slopes_error_cases():
    # Shape mismatches, missing names, empty mask, zero denom and
    # non-finite slopes all raise ValueError.
    X = np.ones((2, len(_NAMES)), dtype=float)
    X[:, 0] = np.array([1.0, 2.0])
    mask = np.array([True, True], dtype=bool)
    with pytest.raises(ValueError, match="2-D"):
        cold_impute.fit_slopes(X[0], _NAMES, mask)
    with pytest.raises(ValueError, match="columns"):
        cold_impute.fit_slopes(X, _NAMES[:-1], mask)
    missing = ("elo_differential",) + _NAMES[2:]
    with pytest.raises(ValueError, match="missing"):
        cold_impute.fit_slopes(X[:, : len(missing)], missing, mask)
    with pytest.raises(ValueError, match="length"):
        cold_impute.fit_slopes(
            X, _NAMES, np.array([True], dtype=bool)
        )
    with pytest.raises(ValueError, match="no rows"):
        cold_impute.fit_slopes(
            X, _NAMES, np.array([False, False], dtype=bool)
        )
    zero = X.copy()
    zero[:, 0] = 0.0
    with pytest.raises(ValueError, match="dot"):
        cold_impute.fit_slopes(zero, _NAMES, mask)
    infinite = X.copy()
    infinite[0, 1] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        cold_impute.fit_slopes(infinite, _NAMES, mask)


def test_side_offsets():
    # History side -> 0; cold side with prior -> prior - 1500; cold side
    # without prior -> 0.
    offsets = cold_impute.side_offsets(
        ["A", "B", "C"],
        np.array([True, False, False]),
        {"B": 1420.0},
    )
    assert offsets.tolist() == [0.0, -80.0, 0.0]
    flat = cold_impute.side_offsets(
        ["A", "B"], np.array([False, False]), None
    )
    assert flat.tolist() == [0.0, 0.0]


def test_side_offsets_length_mismatch():
    # A mask length mismatch raises ValueError.
    with pytest.raises(ValueError, match="has_prior"):
        cold_impute.side_offsets(
            ["A", "B"], np.array([True]), None
        )


def test_apply_leaves_zero_delta_rows_byte_identical():
    # delta == 0 rows (including a -0.0 cell) keep their exact bytes.
    X, names, delta = _sample_matrix_and_delta()
    policy = cold_impute.ColdImputePolicy.from_mapping(
        {
            "map_win_rate_diff": 0.25,
            "first_blood_diff": -0.5,
        }
    )
    out = cold_impute.apply_to_matrix(X, names, delta, policy)
    assert out[0].tobytes() == X[0].tobytes()
    assert np.signbit(out[0, 1])
    vector = cold_impute.apply_to_vector(
        X[0], names, delta[0], policy
    )
    assert vector.tobytes() == X[0].tobytes()


def test_apply_matrix_and_vector_bit_identical():
    # The batched and single-row paths agree bit-for-bit on every row.
    X, names, delta = _sample_matrix_and_delta()
    policy = cold_impute.ColdImputePolicy.from_mapping(
        {
            "map_win_rate_diff": 0.013,
            "acs_form_diff": -0.7,
            "rating_form_diff": 1.1,
            "attack_side_win_rate_diff": 0.003,
            "signed_margin_diff": 0.21,
            "first_blood_diff": -0.004,
        }
    )
    matrix = cold_impute.apply_to_matrix(X, names, delta, policy)
    for row in range(X.shape[0]):
        expected = cold_impute.apply_to_vector(
            X[row], names, delta[row], policy
        )
        assert matrix[row].tobytes() == expected.tobytes()


def test_apply_changes_only_imputed_columns():
    # Only the six imputed columns change, by slope * delta.
    X, names, delta = _sample_matrix_and_delta()
    policy = cold_impute.ColdImputePolicy.from_mapping(
        {
            "map_win_rate_diff": 0.25,
            "first_blood_diff": -0.5,
        }
    )
    out = cold_impute.apply_to_matrix(X, names, delta, policy)
    # Column 0 (elo_differential) and non-policy columns are untouched.
    assert out[:, 0].tobytes() == X[:, 0].tobytes()
    assert out[:, 2].tobytes() == X[:, 2].tobytes()
    for row in (1, 2):
        assert out[row, 1] == X[row, 1] + 0.25 * delta[row]
        assert out[row, 6] == X[row, 6] - 0.5 * delta[row]


def test_apply_errors():
    # Missing names, shape mismatches and non-finite delta raise.
    X, names, delta = _sample_matrix_and_delta()
    policy = cold_impute.ColdImputePolicy(slopes=())
    with pytest.raises(ValueError, match="columns"):
        cold_impute.apply_to_matrix(X, names[:-1], delta, policy)
    with pytest.raises(ValueError, match="length"):
        cold_impute.apply_to_matrix(
            X, names, np.array([0.0, 1.0]), policy
        )
    with pytest.raises(ValueError, match="finite"):
        cold_impute.apply_to_matrix(
            X, names, np.array([0.0, np.nan, 1.0]), policy
        )
    with pytest.raises(ValueError, match="2-D"):
        cold_impute.apply_to_matrix(X[0], names, 1.0, policy)
    bad = cold_impute.ColdImputePolicy.from_mapping(
        {"map_win_rate_diff": 1.0}
    )
    with pytest.raises(ValueError, match="missing"):
        cold_impute.apply_to_matrix(X[:, 2:], names[2:], delta, bad)
    with pytest.raises(ValueError, match="1-D"):
        cold_impute.apply_to_vector(X, names, 1.0, policy)
    with pytest.raises(ValueError, match="elements"):
        cold_impute.apply_to_vector(X[0, :-1], names, 1.0, policy)
    with pytest.raises(ValueError, match="finite"):
        cold_impute.apply_to_vector(
            X[0], names, float("nan"), policy
        )


def test_feature_names_align_with_shared():
    # Every imputed feature is a member of models._shared.FEATURE_NAMES.
    for name in cold_impute.COLD_IMPUTE_FEATURES:
        assert name in _shared.FEATURE_NAMES
