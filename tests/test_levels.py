"""Tests for presentation/levels.py (P43/P44 display levels)."""

import copy
import logging

import pytest

from presentation import levels


class _RecordingHistory:
    """A fake ``TeamHistory`` that records every lookup it receives.

    Attributes:
        calls: The list of ``(team_id, cutoff)`` pairs queried in order.
        data: The mapping from ``(team_id, cutoff)`` to a
            ``(matches, maps)`` pair, or from ``team_id`` to a pair when
            the cutoff is ignored.
        ignore_cutoff: When True, lookups key only on the team id.
        raises: An optional exception instance raised on every lookup.
    """

    def __init__(self, data, *, ignore_cutoff=False, raises=None):
        """Initialise the recording history.

        Args:
            data: Mapping of ``(team_id, cutoff)`` (or just ``team_id``
                when ``ignore_cutoff`` is true) to ``(matches, maps)``.
            ignore_cutoff: Whether lookups ignore the cutoff argument.
            raises: Optional exception to raise on every call.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.calls = []
        self.data = data
        self.ignore_cutoff = ignore_cutoff
        self.raises = raises

    def __call__(self, team_id, cutoff):
        """Record one lookup and return its mapped history.

        Args:
            team_id: The queried team id string.
            cutoff: The queried cutoff ISO string.

        Returns:
            The mapped ``(matches, maps)`` pair.

        Raises:
            Exception: The configured ``raises`` exception, when set.
            KeyError: When no entry matches the query.
        """
        self.calls.append((team_id, cutoff))
        if self.raises is not None:
            raise self.raises
        if self.ignore_cutoff:
            return self.data[team_id]
        return self.data[(team_id, cutoff)]


def _fixture(match_id="1", width=0.01, team_a="a", team_b="b"):
    """Build a minimal fixture mapping for apply_display_levels tests.

    Args:
        match_id: The fixture match id.
        width: The overall ``mean_band_width`` literal.
        team_a: Team A's id.
        team_b: Team B's id.

    Returns:
        A fixture dict carrying ``match_id``, the two team ids and the
        nested ``overall.veto_sensitivity.mean_band_width`` path.

    Raises:
        Nothing.
    """
    return {
        "match_id": match_id,
        "team_a": {"id": team_a},
        "team_b": {"id": team_b},
        "overall": {
            "veto_sensitivity": {"mean_band_width": width},
        },
    }


def _result(match_id="r1", width=0.01, team_a="a", team_b="b"):
    """Build a minimal completed-result mapping for levels tests.

    Args:
        match_id: The result match id.
        width: The forecast's ``mean_band_width`` (or ``None`` to make
            the result carry ``forecast: None``).
        team_a: Team A's id.
        team_b: Team B's id.

    Returns:
        A result dict whose ``forecast`` is either a minimal forecast
        block with ``cutoff`` and ``overall`` or ``None``.

    Raises:
        Nothing.
    """
    forecast = None
    if width is not None:
        forecast = {
            "cutoff": "2026-01-02T00:00:00",
            "overall": {
                "veto_sensitivity": {"mean_band_width": width},
            },
        }
    return {
        "match_id": match_id,
        "team_a": {"id": team_a},
        "team_b": {"id": team_b},
        "forecast": forecast,
    }


def test_veto_impact_level_boundaries():
    # Just below, at and above each threshold follow the half-open
    # rules; 0.0 is low and a large width is high.
    assert levels.veto_impact_level(0.0) == "low"
    assert levels.veto_impact_level(0.019999) == "low"
    assert levels.veto_impact_level(0.02) == "moderate"
    assert levels.veto_impact_level(0.029999) == "moderate"
    assert levels.veto_impact_level(0.03) == "high"
    assert levels.veto_impact_level(1e6) == "high"
    assert levels.veto_impact_level(
        0.5, moderate_from=0.5, high_from=0.6
    ) == "moderate"
    assert levels.veto_impact_level(
        0.6, moderate_from=0.5, high_from=0.6
    ) == "high"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"),
                                 float("-inf"), -0.001, True])
def test_veto_impact_level_bad_width_raises(bad):
    # Non-finite, negative and boolean widths raise ValueError.
    with pytest.raises(ValueError):
        levels.veto_impact_level(bad)


@pytest.mark.parametrize(
    ("moderate_from", "high_from"),
    [
        (0.0, 0.03),
        (-0.01, 0.03),
        (0.03, 0.03),
        (0.04, 0.03),
        (float("nan"), 0.03),
        (0.02, float("inf")),
        (True, 0.03),
    ],
)
def test_veto_impact_level_bad_thresholds_raise(moderate_from, high_from):
    # Thresholds must satisfy 0 < moderate_from < high_from.
    with pytest.raises(ValueError):
        levels.veto_impact_level(
            0.02,
            moderate_from=moderate_from,
            high_from=high_from,
        )


def test_data_backing_level_boundaries():
    # The weaker side decides: zero maps is no_history, below the
    # constant is limited, at or above it is solid.
    limit = levels.DATA_BACKING_LIMITED_BELOW_MAPS
    assert levels.data_backing_level(0, 50) == "no_history"
    assert levels.data_backing_level(limit - 1, 50) == "limited"
    assert levels.data_backing_level(limit, limit) == "solid"
    assert levels.data_backing_level(50, 0) == "no_history"
    assert levels.data_backing_level(limit, limit - 1) == "limited"
    assert levels.data_backing_level(
        3, 5, limited_below=3
    ) == "solid"
    assert levels.data_backing_level(
        2, 5, limited_below=3
    ) == "limited"


@pytest.mark.parametrize(
    ("maps_a", "maps_b"),
    [
        (-1, 10),
        (10, -1),
        (True, 10),
        (10, False),
        (1.5, 10),
    ],
)
def test_data_backing_level_bad_counts_raise(maps_a, maps_b):
    # Negative, boolean and non-integer counts raise ValueError.
    with pytest.raises(ValueError):
        levels.data_backing_level(maps_a, maps_b)


@pytest.mark.parametrize("bad_limit", [0, -1, True, 2.5])
def test_data_backing_level_bad_limit_raises(bad_limit):
    # limited_below below 1, a bool or a non-int raises ValueError.
    with pytest.raises(ValueError):
        levels.data_backing_level(5, 5, limited_below=bad_limit)


def test_build_data_backing_cold_start_flags_and_weaker_level():
    # Zero maps marks that side cold_start (even with matches played),
    # the top-level flag is the OR, and the level comes from the weaker
    # side's map count.
    zero_maps = levels.build_data_backing((4, 0), (10, 50))
    assert zero_maps == {
        "level": "no_history",
        "team_a": {"matches": 4, "maps": 0, "cold_start": True},
        "team_b": {"matches": 10, "maps": 50, "cold_start": False},
        "cold_start": True,
    }
    limit = levels.DATA_BACKING_LIMITED_BELOW_MAPS
    limited = levels.build_data_backing((5, limit - 1), (30, 60))
    assert limited["level"] == "limited"
    assert limited["team_a"]["cold_start"] is False
    assert limited["cold_start"] is False
    solid = levels.build_data_backing((limit, limit), (40, 90))
    assert solid["level"] == "solid"
    assert solid["cold_start"] is False


@pytest.mark.parametrize(
    "bad_history",
    [(1, -1), (-1, 0), (True, 1), (1, 2, 3), "12", None],
)
def test_build_data_backing_bad_history_raises(bad_history):
    # Malformed histories (bad counts, wrong length, non-sequence)
    # raise ValueError.
    with pytest.raises(ValueError):
        levels.build_data_backing(bad_history, (5, 5))


def test_display_levels_matches_constants():
    # display_levels ships the module constants and returns a fresh
    # dict each call.
    first = levels.display_levels()
    assert first == {
        "data_backing": {
            "limited_below_maps":
                levels.DATA_BACKING_LIMITED_BELOW_MAPS,
        },
        "veto_impact": {
            "moderate_from": levels.VETO_IMPACT_MODERATE_FROM,
            "high_from": levels.VETO_IMPACT_HIGH_FROM,
        },
    }
    first["veto_impact"]["high_from"] = 99
    assert (
        levels.display_levels()["veto_impact"]["high_from"]
        == levels.VETO_IMPACT_HIGH_FROM
    )


def test_apply_display_levels_no_input_mutation():
    # apply_display_levels returns new record dicts and copies every
    # non-null forecast dict without mutating the inputs.
    fixtures = [_fixture(width=0.025)]
    results = [_result(width=0.035), _result("r2", width=None)]
    fixtures_before = copy.deepcopy(fixtures)
    results_before = copy.deepcopy(results)
    history = _RecordingHistory(
        {("a", "2026-01-01T00:00:00"): (30, 50),
         ("b", "2026-01-01T00:00:00"): (30, 55),
         ("a", "2026-01-02T00:00:00"): (25, 30),
         ("b", "2026-01-02T00:00:00"): (25, 35)}
    )
    new_fixtures, new_results, _stats = levels.apply_display_levels(
        fixtures,
        results,
        generated_at="2026-01-01T00:00:00",
        team_history=history,
    )
    assert fixtures == fixtures_before
    assert results == results_before
    assert new_fixtures[0] is not fixtures[0]
    assert new_results[0] is not results[0]
    assert new_results[0]["forecast"] is not results[0]["forecast"]
    assert "veto_impact" not in fixtures[0]
    assert "data_backing" not in results[0]["forecast"]
    assert new_results[1]["forecast"] is None


def test_apply_display_levels_idempotent():
    # Applying the pass to its own output reproduces identical records
    # and stats.
    fixtures = [_fixture(match_id=str(i), width=w)
                for i, w in enumerate((0.01, 0.02, 0.04))]
    results = [
        _result("r1", width=0.03),
        _result("r2", width=None),
    ]
    history = _RecordingHistory(
        {("a", "2026-01-01T00:00:00"): (5, 5),
         ("b", "2026-01-01T00:00:00"): (5, 10),
         ("a", "2026-01-02T00:00:00"): (30, 50),
         ("b", "2026-01-02T00:00:00"): (30, 50)}
    )
    kwargs = {
        "generated_at": "2026-01-01T00:00:00",
        "team_history": history,
    }
    first_f, first_r, first_stats = levels.apply_display_levels(
        fixtures, results, **kwargs
    )
    second_f, second_r, second_stats = levels.apply_display_levels(
        first_f, first_r, **kwargs
    )
    assert second_f == first_f
    assert second_r == first_r
    assert second_stats == first_stats


def test_apply_display_levels_no_history_gives_all_null():
    # team_history=None sets data_backing to None on every fixture and
    # every non-null forecast, with no lookup and no warning.
    fixtures = [_fixture()]
    results = [_result(), _result("r2", width=None)]
    new_fixtures, new_results, stats = levels.apply_display_levels(
        fixtures, results, generated_at="2026-01-01T00:00:00"
    )
    assert new_fixtures[0]["data_backing"] is None
    assert new_results[0]["forecast"]["data_backing"] is None
    assert new_results[1]["forecast"] is None
    assert stats["backing_null"] == 2
    assert stats["veto_low"] == 2


def test_apply_display_levels_failing_history_logs_one_warning(caplog):
    # A raising lookup nulls that record's backing, logs exactly one
    # aggregated WARNING with the failure count and first error, and
    # leaves healthy records intact.
    fixtures = [_fixture("1"), _fixture("2", team_a="ok", team_b="ok")]
    results = [_result()]
    def mixed_history(team_id, cutoff):
        """Return healthy data for the ok team and raise otherwise.

        Args:
            team_id: The queried team id.
            cutoff: The queried cutoff ISO string.

        Returns:
            The ``(matches, maps)`` pair for the ``"ok"`` team.

        Raises:
            KeyError: For any other team id.
        """
        if team_id == "ok":
            return (20, 20)
        raise KeyError(f"no history for {team_id}")

    fixtures = [_fixture("1"), _fixture("2", team_a="ok", team_b="ok")]
    results = []
    with caplog.at_level(logging.WARNING, logger="presentation.levels"):
        new_fixtures, _new_results, stats = levels.apply_display_levels(
            fixtures,
            results,
            generated_at="2026-01-01T00:00:00",
            team_history=mixed_history,
        )
    warnings = [
        record for record in caplog.records
        if record.levelno == logging.WARNING
        and record.name == "presentation.levels"
    ]
    assert len(warnings) == 1
    assert "1 record" in warnings[0].getMessage()
    assert "no history for a" in warnings[0].getMessage()
    assert new_fixtures[0]["data_backing"] is None
    assert new_fixtures[1]["data_backing"]["level"] == "solid"
    assert stats["backing_null"] == 1
    assert stats["backing_solid"] == 1


def test_apply_display_levels_cutoffs_and_recording_history():
    # Fixtures use generated_at and results use forecast["cutoff"]; the
    # recording history proves the exact query pairs.
    history = _RecordingHistory(
        {("a", "2026-01-01T00:00:00"): (10, 10),
         ("b", "2026-01-01T00:00:00"): (10, 10),
         ("a", "2026-01-02T00:00:00"): (30, 30),
         ("b", "2026-01-02T00:00:00"): (30, 30)}
    )
    fixtures = [_fixture()]
    results = [_result()]
    new_fixtures, new_results, stats = levels.apply_display_levels(
        fixtures,
        results,
        generated_at="2026-01-01T00:00:00",
        team_history=history,
    )
    assert history.calls == [
        ("a", "2026-01-01T00:00:00"),
        ("b", "2026-01-01T00:00:00"),
        ("a", "2026-01-02T00:00:00"),
        ("b", "2026-01-02T00:00:00"),
    ]
    assert new_fixtures[0]["data_backing"]["level"] == "limited"
    assert new_results[0]["forecast"]["data_backing"]["level"] == "solid"
    assert stats == {
        "backing_solid": 1,
        "backing_limited": 1,
        "backing_no_history": 0,
        "backing_null": 0,
        "veto_low": 2,
        "veto_moderate": 0,
        "veto_high": 0,
    }


def test_apply_display_levels_stats_counts():
    # Stats sum fixtures and non-null forecasts across every level.
    history = _RecordingHistory(
        {
            ("solid", "2026-01-01T00:00:00"): (30, 30),
            ("limited", "2026-01-01T00:00:00"): (5, 5),
            ("none", "2026-01-01T00:00:00"): (0, 0),
        }
    )
    fixtures = [
        _fixture("1", 0.01, "solid", "solid"),
        _fixture("2", 0.02, "limited", "solid"),
        _fixture("3", 0.03, "none", "solid"),
    ]
    results = [
        _result("r1", 0.03),
        _result("r2", 0.01),
        _result("r3", width=None),
    ]
    # Give a/b history entries for the default-id result teams.
    history.data[("a", "2026-01-02T00:00:00")] = (40, 40)
    history.data[("b", "2026-01-02T00:00:00")] = (40, 40)
    _fixtures, _results, stats = levels.apply_display_levels(
        fixtures,
        results,
        generated_at="2026-01-01T00:00:00",
        team_history=history,
    )
    assert stats == {
        "backing_solid": 3,
        "backing_limited": 1,
        "backing_no_history": 1,
        "backing_null": 0,
        "veto_low": 2,
        "veto_moderate": 1,
        "veto_high": 2,
    }


def test_apply_display_levels_stability_across_generated_at():
    # D6: with identical records and a history that ignores the cutoff,
    # changing generated_at changes only fixture veto-level inputs, so
    # the output records (and their data backing) are identical.
    history = _RecordingHistory(
        {"a": (30, 40), "b": (30, 45)},
        ignore_cutoff=True,
    )
    fixtures = [_fixture(width=0.025)]
    results = [_result(width=0.035)]
    first_f, first_r, _ = levels.apply_display_levels(
        fixtures,
        results,
        generated_at="2026-01-01T00:00:00",
        team_history=history,
    )
    second_f, second_r, _ = levels.apply_display_levels(
        fixtures,
        results,
        generated_at="2026-06-01T00:00:00",
        team_history=history,
    )
    assert second_f == first_f
    assert second_r == first_r
    assert "cutoff" not in first_f[0]["data_backing"]
    assert "cutoff" not in first_r[0]["forecast"]["data_backing"]


def test_apply_display_levels_malformed_width_propagates():
    # A malformed mean_band_width is a data/programming bug and raises
    # ValueError rather than nulling the field.
    with pytest.raises(ValueError):
        levels.apply_display_levels(
            [_fixture(width=-1)],
            [],
            generated_at="2026-01-01T00:00:00",
        )
