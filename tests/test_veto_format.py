"""Tests for the veto actor-order format table (M47.1d)."""

import pytest

from utils.veto_format import (
    ALTERNATING_ACTORS,
    GRAND_FINAL_BO5_ACTORS,
    actor_order,
    is_grand_final,
    normalize_series_stage,
)


# Bo1/Bo3/Bo5 with no stage keep strict alternation.
def test_actor_order_default_alternates():
    for best_of in ("Bo1", "Bo3", "Bo5"):
        assert actor_order(best_of) == ALTERNATING_ACTORS
        assert actor_order(best_of, None) == ALTERNATING_ACTORS


# A Bo5 Grand Final uses the upper-bracket advantage actor order.
def test_actor_order_bo5_grand_final_advantage():
    assert actor_order("Bo5", "Playoffs: Grand Final") == (
        "a", "a", "a", "b", "a", "b", None
    )
    assert GRAND_FINAL_BO5_ACTORS == ("a", "a", "a", "b", "a", "b", None)


# Whitespace and case in the stage label do not defeat the predicate.
def test_grand_final_whitespace_and_case():
    for label in (
        "Playoffs: \n\t\t Grand Final",
        "PLAYOFFS: grand final",
        "Grand Final",
    ):
        assert is_grand_final(label)
        assert actor_order("Bo5", label) == GRAND_FINAL_BO5_ACTORS


# Lower/Upper Finals (any stage prefix) stay alternating.
def test_lower_and_upper_finals_alternate():
    for label in (
        "Playoffs: Lower Final",
        "Playoffs: Upper Final",
        "Play-Ins: Lower Final",
    ):
        assert not is_grand_final(label)
        assert actor_order("Bo5", label) == ALTERNATING_ACTORS


# A Bo3/Bo1 Grand Final still alternates (D1).
def test_non_bo5_grand_final_alternates():
    for best_of in ("Bo3", "Bo1"):
        assert actor_order(best_of, "Playoffs: Grand Final") == (
            ALTERNATING_ACTORS
        )


# Blank stages are unknown and normalise to None (D2).
def test_blank_stage_is_unknown():
    for label in ("", "   ", "\n\t"):
        assert normalize_series_stage(label) is None
        assert not is_grand_final(label)
        assert actor_order("Bo5", label) == ALTERNATING_ACTORS


# Non-string, non-None stages raise ValueError naming type and value.
def test_non_str_stage_raises():
    for bad in (5, ["x"]):
        with pytest.raises(ValueError) as excinfo:
            normalize_series_stage(bad)
        assert type(bad).__name__ in str(excinfo.value)
        assert repr(bad) in str(excinfo.value)
        with pytest.raises(ValueError):
            is_grand_final(bad)
        for best_of in ("Bo1", "Bo3", "Bo5"):
            with pytest.raises(ValueError):
                actor_order(best_of, bad)
