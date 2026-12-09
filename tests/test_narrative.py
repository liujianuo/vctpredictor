"""Tests for ``presentation.narrative`` (P20, task 085).

Every test uses hand-built minimal fixture dicts and exact-string
assertions, so the four branches, the headline cases, the thresholds
loader and the D5 rounding rule are all pinned without any model or
artifact on disk.
"""

import json

import pytest

from presentation import narrative
from utils.config import ConfigError


def _thresholds(**overrides):
    """Build :class:`NarrativeThresholds` with the D3 defaults.

    Args:
        **overrides: Keys to replace in the defaults.

    Returns:
        A frozen :class:`NarrativeThresholds`.

    Raises:
        Nothing.
    """
    base = {
        "min_vetos_backing": 2,
        "flip_min_p_played": 0.25,
        "swing_min": 0.05,
    }
    base.update(overrides)
    return narrative.NarrativeThresholds(**base)


THRESHOLDS = _thresholds()


def _fixture(
    *, p=0.7, top_vetos=None, map_leverage=None, a="Team A", b="Team B"
):
    """Build a minimal assembled-fixture dict for :func:`build_narrative`.

    Args:
        p: ``overall.p_a_wins_series``.
        top_vetos: The ``top_vetos`` listing (defaults to ``[]``).
        map_leverage: The ``map_leverage`` table (defaults to ``[]``).
        a: Team A's display name.
        b: Team B's display name.

    Returns:
        A dict with exactly the five key groups ``build_narrative`` reads.

    Raises:
        Nothing.
    """
    return {
        "team_a": {"name": a},
        "team_b": {"name": b},
        "overall": {"p_a_wins_series": p},
        "top_vetos": [] if top_vetos is None else top_vetos,
        "map_leverage": [] if map_leverage is None else map_leverage,
    }


def _map(map_name, *, p_played, p_a_given_played, swing, n_vetos_backing):
    """Build one ``map_leverage`` entry.

    Args:
        map_name: The map's name.
        p_played: The probability-weighted played share.
        p_a_given_played: P(A wins series | this map played).
        swing: ``p_a_given_played - p_a_given_not``.
        n_vetos_backing: The backing count.

    Returns:
        A :class:`presentation.contract.MapLeverage`-shaped dict.

    Raises:
        Nothing.
    """
    return {
        "map_name": map_name,
        "p_played": p_played,
        "p_a_given_played": p_a_given_played,
        "swing": swing,
        "n_vetos_backing": n_vetos_backing,
    }


def _veto(p_a_wins_series):
    """Build one ``top_vetos`` entry with only the read field.

    Args:
        p_a_wins_series: The ranked entry's P(A wins series).

    Returns:
        A dict with just ``p_a_wins_series``.

    Raises:
        Nothing.
    """
    return {"p_a_wins_series": p_a_wins_series}


# --- (a) headline + rounding -------------------------------------------


def test_headline_a_favoured():
    # p > 0.5, empty map_leverage -> decline to the headline alone.
    fixture = _fixture(p=0.7)
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team A is favoured at 70%."
    )


def test_headline_b_favoured():
    # p < 0.5 -> the B-side probability is 1 - p.
    fixture = _fixture(p=0.3)
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team B is favoured at 70%."
    )


def test_headline_level():
    # p == 0.5 has the level wording.
    fixture = _fixture(p=0.5)
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team A and Team B are level at 50%."
    )


def test_pct_matches_js_round_not_python_round():
    # D5: floor(x*100 + 0.5) == JS Math.round(x*100). Python round() is
    # banker's rounding: round(12.5) == 12 and round(0.5) == 0.
    assert narrative._pct(0.125) == 13
    assert narrative._pct(0.005) == 1


# --- (b) decline --------------------------------------------------------


def test_decline_empty_map_leverage():
    fixture = _fixture(p=0.7)
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team A is favoured at 70%."
    )


def test_decline_every_map_below_backing():
    fixture = _fixture(
        p=0.7,
        map_leverage=[
            _map("Pearl", p_played=0.5, p_a_given_played=0.3, swing=-0.4,
                 n_vetos_backing=1),
        ],
    )
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team A is favoured at 70%."
    )


def test_decline_flip_candidate_below_backing():
    # A map that WOULD flip the favourite, but with only one backing veto,
    # is not eligible -> decline, not flip.
    fixture = _fixture(
        p=0.7,
        map_leverage=[
            _map("Pearl", p_played=0.5, p_a_given_played=0.3, swing=-0.4,
                 n_vetos_backing=1),
        ],
    )
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team A is favoured at 70%."
    )


# --- (c) flip -----------------------------------------------------------


def test_flip_exact_sentence_a_to_b():
    fixture = _fixture(
        p=0.7,
        map_leverage=[
            _map("Pearl", p_played=0.4, p_a_given_played=0.3, swing=-0.4,
                 n_vetos_backing=2),
        ],
    )
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team A is favoured at 70% — but if the veto reaches Pearl, "
        "Team B becomes the favourite at 70%."
    )


def test_flip_exact_sentence_b_to_a():
    fixture = _fixture(
        p=0.3,
        map_leverage=[
            _map("Ascent", p_played=0.4, p_a_given_played=0.7, swing=0.4,
                 n_vetos_backing=2),
        ],
    )
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team B is favoured at 70% — but if the veto reaches Ascent, "
        "Team A becomes the favourite at 70%."
    )


def test_flip_p_played_boundary():
    # Exactly 0.25 qualifies; 0.2499 falls through to the range branch.
    qualify = _fixture(
        p=0.7,
        top_vetos=[_veto(0.75), _veto(0.4)],
        map_leverage=[
            _map("Pearl", p_played=0.25, p_a_given_played=0.3, swing=-0.4,
                 n_vetos_backing=2),
        ],
    )
    assert narrative.build_narrative(qualify, THRESHOLDS) == (
        "Team A is favoured at 70% — but if the veto reaches Pearl, "
        "Team B becomes the favourite at 70%."
    )

    fallthrough = _fixture(
        p=0.7,
        top_vetos=[_veto(0.75), _veto(0.4)],
        map_leverage=[
            _map("Pearl", p_played=0.2499, p_a_given_played=0.3, swing=-0.4,
                 n_vetos_backing=2),
        ],
    )
    assert narrative.build_narrative(fallthrough, THRESHOLDS) == (
        "Team A is favoured at 70%. Across the 2 most likely vetos, "
        "the odds for Team A range from 40% to 75%."
    )


def test_flip_first_candidate_in_leverage_order_wins():
    # Two eligible flip candidates: the first in map_leverage order names
    # the map, regardless of swing size.
    fixture = _fixture(
        p=0.7,
        map_leverage=[
            _map("Ascent", p_played=0.3, p_a_given_played=0.3, swing=-0.4,
                 n_vetos_backing=2),
            _map("Pearl", p_played=0.4, p_a_given_played=0.2, swing=-0.5,
                 n_vetos_backing=3),
        ],
    )
    text = narrative.build_narrative(fixture, THRESHOLDS)
    assert "veto reaches Ascent" in text
    assert "veto reaches Pearl" not in text


# --- (d) range ----------------------------------------------------------


def test_range_exact_sentence_a_favourite():
    fixture = _fixture(
        p=0.7,
        top_vetos=[_veto(0.75), _veto(0.4)],
        map_leverage=[
            _map("Ascent", p_played=0.3, p_a_given_played=0.8, swing=0.2,
                 n_vetos_backing=2),
        ],
    )
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team A is favoured at 70%. Across the 2 most likely vetos, "
        "the odds for Team A range from 40% to 75%."
    )


def test_range_b_favourite_uses_one_minus_p():
    fixture = _fixture(
        p=0.3,
        top_vetos=[_veto(0.75), _veto(0.4)],
        map_leverage=[
            _map("Ascent", p_played=0.3, p_a_given_played=0.2, swing=-0.2,
                 n_vetos_backing=2),
        ],
    )
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team B is favoured at 70%. Across the 2 most likely vetos, "
        "the odds for Team B range from 25% to 60%."
    )


def test_range_level_case_uses_a():
    fixture = _fixture(
        p=0.5,
        top_vetos=[_veto(0.75), _veto(0.4)],
        map_leverage=[
            _map("Ascent", p_played=0.3, p_a_given_played=0.8, swing=0.2,
                 n_vetos_backing=2),
        ],
    )
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team A and Team B are level at 50%. Across the 2 most likely "
        "vetos, the odds for Team A range from 40% to 75%."
    )


def test_range_identical_team_names_b_favourite():
    # Finding 1: the side is chosen by p, never by display-name equality,
    # so identical team names still take B's (1 - p_a) range.
    fixture = _fixture(
        p=0.3,
        a="Same",
        b="Same",
        top_vetos=[_veto(0.2), _veto(0.4)],
        map_leverage=[
            _map("Ascent", p_played=0.3, p_a_given_played=0.2, swing=-0.2,
                 n_vetos_backing=2),
        ],
    )
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Same is favoured at 70%. Across the 2 most likely vetos, "
        "the odds for Same range from 60% to 80%."
    )


@pytest.mark.parametrize("swing", [0.05, -0.05])
def test_range_swing_boundary_absolute(swing):
    # Exactly 0.05 qualifies in either sign (|swing| is compared).
    fixture = _fixture(
        p=0.7,
        top_vetos=[_veto(0.75), _veto(0.4)],
        map_leverage=[
            _map("Ascent", p_played=0.3, p_a_given_played=0.8, swing=swing,
                 n_vetos_backing=2),
        ],
    )
    assert "range from 40% to 75%" in narrative.build_narrative(
        fixture, THRESHOLDS
    )


# --- (e) little effect --------------------------------------------------


def test_little_effect():
    fixture = _fixture(
        p=0.7,
        top_vetos=[_veto(0.75), _veto(0.4)],
        map_leverage=[
            _map("Ascent", p_played=0.3, p_a_given_played=0.8, swing=0.0499,
                 n_vetos_backing=2),
        ],
    )
    assert narrative.build_narrative(fixture, THRESHOLDS) == (
        "Team A is favoured at 70%. The veto has little effect on the "
        "outcome."
    )


# --- (f) backing boundary ----------------------------------------------


def test_backing_exactly_two_is_eligible():
    # n_vetos_backing == 2 passes the eligibility filter and reaches the
    # range branch (no flip, |swing| >= 0.05).
    fixture = _fixture(
        p=0.7,
        top_vetos=[_veto(0.75), _veto(0.4)],
        map_leverage=[
            _map("Ascent", p_played=0.3, p_a_given_played=0.8, swing=0.1,
                 n_vetos_backing=2),
        ],
    )
    assert "range from 40% to 75%" in narrative.build_narrative(
        fixture, THRESHOLDS
    )


# --- (g) forbidden wording ---------------------------------------------


@pytest.mark.parametrize(
    "fixture",
    [
        # one representative fixture per branch
        _fixture(p=0.7),
        _fixture(
            p=0.7,
            map_leverage=[
                _map("Pearl", p_played=0.4, p_a_given_played=0.3,
                     swing=-0.4, n_vetos_backing=2),
            ],
        ),
        _fixture(
            p=0.7,
            top_vetos=[_veto(0.75), _veto(0.4)],
            map_leverage=[
                _map("Ascent", p_played=0.3, p_a_given_played=0.8,
                     swing=0.2, n_vetos_backing=2),
            ],
        ),
        _fixture(
            p=0.7,
            top_vetos=[_veto(0.75), _veto(0.4)],
            map_leverage=[
                _map("Ascent", p_played=0.3, p_a_given_played=0.8,
                     swing=0.0499, n_vetos_backing=2),
            ],
        ),
    ],
)
def test_no_favours_or_because(fixture):
    # §5.4(b): no causal wording and never "favours" with a map subject.
    text = narrative.build_narrative(fixture, THRESHOLDS)
    assert "favours" not in text
    assert "because" not in text


# --- (h) load_thresholds ------------------------------------------------


def test_load_thresholds_repo_config():
    loaded = narrative.load_thresholds()
    assert loaded == THRESHOLDS


@pytest.mark.parametrize(
    "section,key",
    [
        ({"min_vetos_backing": 2, "flip_min_p_played": 0.25}, "swing_min"),
        ({"min_vetos_backing": 2, "swing_min": 0.05}, "flip_min_p_played"),
        (
            {"min_vetos_backing": 2, "flip_min_p_played": 0.25,
             "swing_min": 0.05, "extra": 1},
            "extra",
        ),
        ({"min_vetos_backing": 0, "flip_min_p_played": 0.25,
          "swing_min": 0.05}, "min_vetos_backing"),
        ({"min_vetos_backing": True, "flip_min_p_played": 0.25,
          "swing_min": 0.05}, "min_vetos_backing"),
        ({"min_vetos_backing": 2, "flip_min_p_played": 0,
          "swing_min": 0.05}, "flip_min_p_played"),
        ({"min_vetos_backing": 2, "flip_min_p_played": 1.5,
          "swing_min": 0.05}, "flip_min_p_played"),
        ({"min_vetos_backing": 2, "flip_min_p_played": 0.25,
          "swing_min": 0}, "swing_min"),
        ({"min_vetos_backing": 2, "flip_min_p_played": 0.25,
          "swing_min": 1}, "swing_min"),
    ],
)
def test_load_thresholds_invalid_cases(tmp_path, section, key):
    # Each invalid value raises ConfigError naming the offending key.
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"narrative": section}), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match=key):
        narrative.load_thresholds(path)


def test_load_thresholds_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        narrative.load_thresholds(tmp_path / "nope.json")


def test_load_thresholds_missing_section(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"region": "emea"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="narrative"):
        narrative.load_thresholds(path)


def test_load_thresholds_not_an_object(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"narrative": 5}), encoding="utf-8")
    with pytest.raises(ConfigError, match="narrative"):
        narrative.load_thresholds(path)
