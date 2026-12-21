"""Tests for the presentation wire data contract (roadmap P1).

Pure in-memory tests: no real cache/data directories and no network.
Synthetic minimal and maximal artifact dicts are validated against the
checked-in ``presentation/contract.schema.json``, deliberately-invalid
variants assert each contract rule is enforced, and a drift-guard test
cross-checks the Python-side TypedDict field sets against the schema's
declared properties so the two representations cannot silently diverge.
"""

import copy

import pytest
from jsonschema.exceptions import ValidationError

from presentation import contract, levels


def _per_map(map_name="Ascent", with_intervals=False):
    """Build a valid ``PerMap`` wire dict.

    Args:
        map_name: The played map's normalized name.
        with_intervals: When True, populate ``interval_low`` /
            ``interval_high`` with length-4 number arrays; when False,
            leave both ``None`` ("not computed").

    Returns:
        A ``PerMap`` dict with the four fixed-order probabilities
        ``[0.5, 0.1, 0.1, 0.3]`` (A-regulation, A-OT, B-OT,
        B-regulation), ``n_games_backing`` 0, and ``p_a_wins_map`` /
        ``p_overtime`` derived consistently from those probabilities.

    Raises:
        Nothing.
    """
    entry = {
        "map_name": map_name,
        "probabilities": [0.5, 0.1, 0.1, 0.3],
        "interval_low": None,
        "interval_high": None,
        "n_games_backing": 0,
        "p_a_wins_map": 0.6,
        "p_overtime": 0.2,
    }
    if with_intervals:
        entry["interval_low"] = [0.3, 0.0, 0.0, 0.2]
        entry["interval_high"] = [0.7, 0.3, 0.3, 0.5]
    return entry


def _veto_action(
    step_index=0,
    action="ban",
    team="397",
    team_name="Team A",
    map_name="Ascent",
):
    """Build a valid ``VetoAction`` wire dict.

    Args:
        step_index: The 0-based position in the veto sequence.
        action: One of ``"ban"``, ``"pick"`` or ``"decider"``.
        team: The acting team's stable ``team_id``.
        team_name: The acting team's display name.
        map_name: The chosen map's normalized name.

    Returns:
        A ``VetoAction`` dict with the given values.

    Raises:
        Nothing.
    """
    return {
        "step_index": step_index,
        "team": team,
        "team_name": team_name,
        "action": action,
        "map_name": map_name,
    }


def _seven_actions():
    """Build the canonical 7-step Bo3 veto sequence.

    Returns:
        A list of seven ``VetoAction`` dicts in step order — the Bo3
        shape ``ban, ban, pick, pick, ban, ban, decider`` from
        ``models.greedy_veto_simulator.ACTION_SEQUENCES`` — with team
        ids alternating by step-index parity and the decider last.

    Raises:
        Nothing.
    """
    sequence = ("ban", "ban", "pick", "pick", "ban", "ban", "decider")
    maps = ("Ascent", "Haven", "Lotus", "Split", "Summit", "Abyss", "Sunset")
    return [
        _veto_action(
            step_index=index,
            action=action,
            team="397" if index % 2 == 0 else "398",
            team_name="Team A" if index % 2 == 0 else "Team B",
            map_name=maps[index],
        )
        for index, action in enumerate(sequence)
    ]


def _overall(greedy_rank=None, with_intervals=False, with_greedy_veto=False):
    """Build a valid ``OverallResult`` wire dict.

    Args:
        greedy_rank: The ``greedy_rank`` value (a number, or ``None``).
        with_intervals: Whether the per-map entries carry populated
            (non-null) interval vectors.
        with_greedy_veto: Whether ``greedy_veto`` carries the full
            7-step sequence (True) or an empty list (False).

    Returns:
        An ``OverallResult`` dict with a populated ``veto_sensitivity``
        block, one ``per_map`` entry, a length-4
        ``series_probabilities`` vector, and the requested
        ``greedy_veto`` / ``greedy_rank``.

    Raises:
        Nothing.
    """
    return {
        "series_probabilities": [0.4, 0.3, 0.2, 0.1],
        "p_a_wins_series": 0.7,
        "veto_sensitivity": {
            "unweighted_band_low": [0.3, 0.2, 0.1, 0.0],
            "unweighted_band_high": [0.5, 0.4, 0.3, 0.2],
            "band_widths": [0.2, 0.2, 0.2, 0.2],
            "mean_band_width": 0.2,
            "weighted_mean": [0.4, 0.3, 0.2, 0.1],
            "weighted_variance": [0.01, 0.01, 0.01, 0.01],
        },
        "per_map": [_per_map("Ascent", with_intervals)],
        "greedy_veto": _seven_actions() if with_greedy_veto else [],
        "greedy_rank": greedy_rank,
    }


def _ranked_veto(rank=1, with_intervals=True):
    """Build a valid ``RankedVeto`` wire dict.

    Args:
        rank: The 1-based rank in the top-N listing.
        with_intervals: Whether the per-map entries carry populated
            intervals.

    Returns:
        A ``RankedVeto`` dict with the full 7-action sequence, two
        ``per_map`` entries, an exact-M30 ``series_probabilities``
        vector, and — critically — no ``veto_sensitivity`` and no
        ``top_vetos`` key (the structurally-omitted fields).

    Raises:
        Nothing.
    """
    return {
        "rank": rank,
        "veto_probability": 0.4,
        "actions": _seven_actions(),
        "per_map": [
            _per_map("Ascent", with_intervals),
            _per_map("Haven", with_intervals),
        ],
        "series_probabilities": [0.2, 0.3, 0.3, 0.2],
        "p_a_wins_series": 0.5,
        "favorite_flips": False,
    }


def _leverage_entry():
    """Build a valid ``MapLeverage`` wire dict.

    Returns:
        A ``MapLeverage`` dict for one map.

    Raises:
        Nothing.
    """
    return {
        "map_name": "Haven",
        "p_played": 0.5,
        "p_a_given_played": 0.6,
        "p_a_given_not": 0.4,
        "swing": 0.2,
        "flips_favorite": False,
        "n_vetos_backing": 5,
    }


def _fixture(
    match_id="1",
    greedy_rank=None,
    with_intervals=False,
    with_greedy_veto=False,
    top_vetos=(),
    map_leverage=(),
    coverage_mass=0.0,
    narrative="",
):
    """Build a valid ``Fixture`` wire dict.

    Args:
        match_id: The fixture's match id string.
        greedy_rank: The ``overall.greedy_rank`` value (a number, or
            ``None``).
        with_intervals: Whether the per-map entries carry populated
            (non-null) interval vectors.
        with_greedy_veto: Whether ``overall.greedy_veto`` carries the
            full 7-step sequence (True) or an empty list (False).
        top_vetos: The ``top_vetos`` entries (defaults to empty).
        map_leverage: The ``map_leverage`` entries (defaults to empty).
        coverage_mass: The ``coverage_mass`` value.
        narrative: The ``narrative`` string.

    Returns:
        A ``Fixture`` dict with a Bo3 ``outcome_order`` /
        ``scoreline_labels`` pair, fixed team_a/team_b, and the
        requested overall/top_vetos/map_leverage/coverage_mass/
        narrative.

    Raises:
        Nothing.
    """
    return {
        "match_id": match_id,
        "event": "Example Event",
        "event_id": 9901,
        "event_key": "9901",
        "in_home_window": True,
        "scheduled_at": "2026-08-28T12:00:00",
        "best_of": "Bo3",
        "best_of_int": 3,
        "bo5_unvalidated": False,
        "team_a": {
            "id": "397",
            "name": "Team A",
            "tag": None,
            "logo": None,
            "color": None,
        },
        "team_b": {
            "id": "398",
            "name": "Team B",
            "tag": None,
            "logo": None,
            "color": None,
        },
        "outcome_order": [[2, 0], [2, 1], [1, 2], [0, 2]],
        "scoreline_labels": ["2-0", "2-1", "1-2", "0-2"],
        "status": "upcoming",
        "overall": _overall(
            greedy_rank=greedy_rank,
            with_intervals=with_intervals,
            with_greedy_veto=with_greedy_veto,
        ),
        "top_vetos": list(top_vetos),
        "coverage_mass": coverage_mass,
        "map_leverage": list(map_leverage),
        "narrative": narrative,
        "data_backing": None,
        "veto_impact": "high",
    }


def _completed_map(
    map_index=0,
    map_name="Ascent",
    a_score=13,
    b_score=10,
    winner="a",
    overtime=False,
    outcome_label="A-regulation",
    outcome_index=0,
):
    """Build a valid ``ResultMap`` wire dict.

    Args:
        map_index: The map's series index.
        map_name: The map's name.
        a_score: Rounds won by A.
        b_score: Rounds won by B.
        winner: ``"a"`` or ``"b"``.
        overtime: Whether the map went to overtime.
        outcome_label: One of the four outcome labels.
        outcome_index: The label's 0-based index.

    Returns:
        A ``ResultMap`` dict.

    Raises:
        Nothing.
    """
    return {
        "map_index": map_index,
        "map_name": map_name,
        "a_score": a_score,
        "b_score": b_score,
        "winner": winner,
        "overtime": overtime,
        "outcome_label": outcome_label,
        "outcome_index": outcome_index,
    }


def _completed_result(veto=None):
    """Build a valid ``Result`` wire dict (two A map wins, 2-0).

    Args:
        veto: The ``veto`` value (a list of ``ResultVetoAction`` dicts
            or ``None``).

    Returns:
        A ``Result`` dict with ``series_score`` ``[2, 0]``, winner
        ``"a"``, two maps and ``maps_complete`` true.

    Raises:
        Nothing.
    """
    return {
        "series_score": [2, 0],
        "winner": "a",
        "veto": veto,
        "maps": [
            _completed_map(),
            _completed_map(
                map_index=1,
                map_name="Haven",
                a_score=14,
                b_score=12,
                overtime=True,
                outcome_label="A-OT",
                outcome_index=1,
            ),
        ],
        "maps_complete": True,
    }


def _completed_result_veto():
    """Build a valid actual veto list for tests.

    Returns:
        A one-element list with a decider ``ResultVetoAction``.

    Raises:
        Nothing.
    """
    return [
        {
            "step_index": 6,
            "action": "decider",
            "map_name": "Sunset",
            "team": None,
            "team_name": None,
            "team_tag": None,
        }
    ]


def _completed_forecast():
    """Build a valid ``Forecast`` wire block for tests.

    Returns:
        A ``Forecast`` dict copying the Bo3 prediction fields.

    Raises:
        Nothing.
    """
    return {
        "forecast_kind": "live",
        "cutoff": "2026-08-27T12:00:00",
        "logged_at": "2026-08-27T12:00:00",
        "model_version": "abc1234",
        "dataset_version": "v1",
        "bo5_unvalidated": False,
        "overall": _overall(with_greedy_veto=True),
        "top_vetos": [],
        "coverage_mass": 0.0,
        "map_leverage": [],
        "narrative": "",
        "data_backing": None,
        "veto_impact": "high",
    }


def _completed_comparison(result=None):
    """Build a valid ``Comparison`` wire dict parallel to a result.

    Args:
        result: The ``Result`` the comparison describes; defaults to
            ``_completed_result()``.

    Returns:
        A ``Comparison`` dict whose ``maps`` parallel ``result.maps``
        and whose veto fields are all null (when ``result.veto`` is
        null).

    Raises:
        Nothing.
    """
    if result is None:
        result = _completed_result()
    maps = [
        {
            "map_index": m["map_index"],
            "map_name": m["map_name"],
            "forecast_source": "greedy",
            "p_actual_outcome": 0.5,
            "p_actual_map_winner": 0.6,
            "map_winner_correct": m["winner"] == "a",
            "probabilities": [0.5, 0.1, 0.1, 0.3],
            "p_a_wins_map": 0.6,
            "n_games_backing": 0,
        }
        for m in result["maps"]
    ]
    has_veto = result["veto"] is not None
    reference = _seven_actions()
    return {
        "veto_reference": "greedy" if has_veto else None,
        "veto_aligned_actions": (
            copy.deepcopy(reference) if has_veto else None
        ),
        "veto_step_swapped": (
            [False] * len(reference) if has_veto else None
        ),
        "veto_step_matches": (
            [True] * len(result["veto"]) if has_veto else None
        ),
        "veto_steps_matched": 1 if has_veto else None,
        "actual_veto_rank": 1 if has_veto else None,
        "predicted_winner": "a",
        "p_actual_winner": 0.7,
        "correct_winner": True,
        "predicted_series_score": [2, 0],
        "predicted_score_index": 0,
        "actual_score_index": 0,
        "p_actual_series_score": 0.4,
        "series_score_correct": True,
        "maps": maps,
        "n_maps_compared": len(maps),
        "n_map_winners_correct": sum(
            1 for m in maps if m["map_winner_correct"]
        ),
    }


def _completed_fixture(
    match_id="c1",
    *,
    with_forecast=True,
    with_veto=False,
    team_ids=("397", "398"),
):
    """Build a valid ``CompletedFixture`` wire dict.

    Args:
        match_id: The completed match id.
        with_forecast: Whether the record carries a forecast and
            comparison (True) or a null forecast with a reason (False).
        with_veto: Whether the result carries an actual veto list.
        team_ids: The ``(team_a_id, team_b_id)`` id pair.

    Returns:
        A ``CompletedFixture`` dict with a Bo3 outcome order/labels.

    Raises:
        Nothing.
    """
    result = _completed_result(
        _completed_result_veto() if with_veto else None
    )
    if with_forecast:
        forecast = _completed_forecast()
        comparison = _completed_comparison(result)
        reason = None
    else:
        forecast = None
        comparison = None
        reason = "no_logged_forecast"
    return {
        "match_id": match_id,
        "event": "Example Event",
        "event_id": 9901,
        "event_key": "9901",
        "scheduled_at": "2026-08-27T12:00:00",
        "best_of": "Bo3",
        "best_of_int": 3,
        "team_a": {
            "id": team_ids[0],
            "name": "Team A",
            "tag": None,
            "logo": None,
            "color": None,
        },
        "team_b": {
            "id": team_ids[1],
            "name": "Team B",
            "tag": None,
            "logo": None,
            "color": None,
        },
        "outcome_order": [[2, 0], [2, 1], [1, 2], [0, 2]],
        "scoreline_labels": ["2-0", "2-1", "1-2", "0-2"],
        "status": "completed",
        "result": result,
        "forecast": forecast,
        "no_forecast_reason": reason,
        "comparison": comparison,
    }


def _minimal_artifact():
    """Build a minimal-but-valid artifact dict.

    Returns:
        An ``Artifact`` dict with one fixture: ``intervals_present``
        False, null intervals throughout, empty ``top_vetos`` /
        ``map_leverage`` / ``greedy_veto``, an empty ``narrative``,
        ``greedy_rank`` null, and an empty stub ``metrics`` object.

    Raises:
        Nothing.
    """
    return {
        "contract_version": 7,
        "generated_at": "2026-08-28T12:00:00",
        "model_version": "abc1234",
        "dataset_version": "v1",
        "knobs": {"n_samples": 30, "seed": 5, "ci_level": 0.9, "top_n": 10},
        "intervals_present": False,
        "fixtures": [_fixture()],
        "results": [],
        "metrics": {},
        "events": [
            {
                "key": "9901",
                "event_id": 9901,
                "name": "Example Event",
                "kind": None,
                "region": None,
                "season": None,
                "status": "current",
                "first_match_at": "2026-08-28T12:00:00",
                "last_match_at": "2026-08-28T12:00:00",
                "n_fixtures": 1,
                "n_results": 0,
            }
        ],
        "home": {
            "window_days": 7,
            "window_start": "2026-08-28T12:00:00",
            "window_end": "2026-09-04T12:00:00",
            "mode": "window",
            "match_ids": ["1"],
        },
        "display_levels": levels.display_levels(),
    }


def _maximal_artifact():
    """Build a maximal-but-valid artifact dict.

    Returns:
        An ``Artifact`` dict with two fixtures and every optional wire
        element populated: ``intervals_present`` True, populated
        interval vectors, a non-empty ``top_vetos`` (full 7-action
        sequence), a non-empty ``map_leverage``, the 7-step
        ``greedy_veto``, and ``greedy_rank`` as a number in the first
        fixture and ``None`` in the second.

    Raises:
        Nothing.
    """
    return {
        "contract_version": 7,
        "generated_at": "2026-08-28T12:00:00",
        "model_version": "abc1234",
        "dataset_version": "v1",
        "knobs": {"n_samples": 30, "seed": 5, "ci_level": 0.9, "top_n": 10},
        "intervals_present": True,
        "results": [
            _completed_fixture("c1", with_forecast=True, with_veto=True),
            _completed_fixture("c2", with_forecast=False),
        ],
        "fixtures": [
            _fixture(
                match_id="1",
                greedy_rank=3,
                with_intervals=True,
                with_greedy_veto=True,
                top_vetos=[_ranked_veto(rank=1, with_intervals=True)],
                map_leverage=[_leverage_entry()],
                coverage_mass=0.4,
                narrative="Team A is favoured unless the veto reaches Haven.",
            ),
            _fixture(
                match_id="2",
                greedy_rank=None,
                with_intervals=True,
                with_greedy_veto=True,
                top_vetos=[_ranked_veto(rank=1, with_intervals=True)],
                map_leverage=[_leverage_entry()],
                coverage_mass=0.4,
                narrative="",
            ),
        ],
        "metrics": {"log_loss": 0.8, "rps": 0.21},
        "events": [
            {
                "key": "9901",
                "event_id": 9901,
                "name": "Example Event",
                "kind": None,
                "region": None,
                "season": None,
                "status": "current",
                "first_match_at": "2026-08-27T12:00:00",
                "last_match_at": "2026-08-28T12:00:00",
                "n_fixtures": 2,
                "n_results": 2,
            }
        ],
        "home": {
            "window_days": 7,
            "window_start": "2026-08-28T12:00:00",
            "window_end": "2026-09-04T12:00:00",
            "mode": "window",
            "match_ids": ["1", "2"],
        },
        "display_levels": levels.display_levels(),
    }


def _artifact_for_best_of(best_of, best_of_int):
    """Build a valid artifact for an arbitrary bo format with one top veto.

    Args:
        best_of: One of ``"Bo1"``, ``"Bo3"`` or ``"Bo5"`` — the
            fixture's bo label.
        best_of_int: The matching map count (``1``, ``3`` or ``5``).

    Returns:
        An ``Artifact`` dict whose single fixture uses the given bo
        format, with ``outcome_order``, ``scoreline_labels``, the
        overall ``series_probabilities`` and the single ranked veto's
        ``series_probabilities`` all at the correct ``best_of_int + 1``
        length (so the artifact is valid for that bo format).

    Raises:
        Nothing.
    """
    scorelines = [[best_of_int - b, b] for b in range(best_of_int + 1)]
    artifact = _minimal_artifact()
    fixture = artifact["fixtures"][0]
    fixture["best_of"] = best_of
    fixture["best_of_int"] = best_of_int
    fixture["outcome_order"] = scorelines
    fixture["scoreline_labels"] = [f"{a}-{b}" for a, b in scorelines]
    fixture["overall"]["series_probabilities"] = [0.1] * (best_of_int + 1)
    fixture["top_vetos"] = [_ranked_veto(rank=1)]
    fixture["top_vetos"][0]["series_probabilities"] = [0.1] * (best_of_int + 1)
    return artifact


def test_minimal_artifact_validates():
    # The minimal artifact (null intervals, empty lists, empty
    # narrative, stub metrics) is valid, and validate_artifact returns
    # None on success (its documented contract).
    assert contract.validate_artifact(_minimal_artifact()) is None


def test_maximal_artifact_validates():
    # The maximal artifact (populated intervals, top_vetos with the
    # full 7-action sequence, map_leverage, greedy_rank as a number and
    # as null across two fixtures) is valid.
    assert contract.validate_artifact(_maximal_artifact()) is None


def test_ranked_veto_with_veto_sensitivity_rejected():
    # A RankedVeto carrying a veto_sensitivity key must be rejected:
    # structurally-constant fields are omitted, not shipped null, and
    # additionalProperties:false enforces the omission.
    artifact = _maximal_artifact()
    artifact["fixtures"][0]["top_vetos"][0]["veto_sensitivity"] = None
    with pytest.raises(ValidationError, match="Additional properties"):
        contract.validate_artifact(artifact)


def test_ranked_veto_with_top_vetos_rejected():
    # Same for a nested top_vetos key on a RankedVeto (G1's recorded
    # consequence: the inner list is always empty and stripped, so it
    # must be absent — not [], not null).
    artifact = _maximal_artifact()
    artifact["fixtures"][0]["top_vetos"][0]["top_vetos"] = []
    with pytest.raises(ValidationError, match="Additional properties"):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("probabilities", [0.5, 0.1, 0.1]),
        ("probabilities", [0.5, 0.1, 0.1, 0.2, 0.1]),
        ("interval_low", [0.3, 0.1]),
        ("interval_high", [0.3, 0.1, 0.1, 0.1, 0.2]),
    ],
)
def test_length_4_vector_wrong_length_rejected(field, bad):
    # Per-map probability/interval vectors are exactly length 4: both
    # under-length and over-length vectors are rejected.
    artifact = _maximal_artifact()
    artifact["fixtures"][0]["top_vetos"][0]["per_map"][0][field] = bad
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_probability_shipped_as_string_rejected():
    # Floats are shipped as numbers, never formatted strings: a "30%"
    # string in a probability vector is rejected (every probability
    # field is typed "number" in the schema).
    artifact = _maximal_artifact()
    artifact["fixtures"][0]["top_vetos"][0]["per_map"][0]["probabilities"][0] = (
        "30%"
    )
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_missing_required_top_level_field_rejected():
    # A missing required top-level field (metrics) is rejected — the
    # artifact is complete on day one per decision D, so every top-level
    # field is non-optional.
    artifact = _minimal_artifact()
    del artifact["metrics"]
    with pytest.raises(ValidationError, match="'metrics' is a required property"):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("best_of", "Bo7"),
        ("best_of_int", 7),
        ("action", "skip"),
    ],
)
def test_enum_out_of_set_rejected(field, bad):
    # best_of / best_of_int / action are closed enums; a value outside
    # the allowed set is rejected.
    artifact = _maximal_artifact()
    if field == "action":
        artifact["fixtures"][0]["top_vetos"][0]["actions"][0]["action"] = bad
    else:
        artifact["fixtures"][0][field] = bad
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize(
    ("best_of", "best_of_int", "expected"),
    [("Bo1", 1, 2), ("Bo3", 3, 4), ("Bo5", 5, 6)],
)
def test_series_probabilities_correct_length_validates(
    best_of, best_of_int, expected
):
    # Both the overall and the ranked-veto series_probabilities must be
    # exactly best_of_int + 1 long; a correct-length artifact validates
    # for all three bo formats (the if/then mapping is right, not just
    # for Bo3).
    artifact = _artifact_for_best_of(best_of, best_of_int)
    assert contract.validate_artifact(artifact) is None


@pytest.mark.parametrize(
    ("best_of", "best_of_int", "expected"),
    [("Bo1", 1, 2), ("Bo3", 3, 4), ("Bo5", 5, 6)],
)
@pytest.mark.parametrize("location", ["overall", "top_vetos"])
@pytest.mark.parametrize("delta", [-1, 1])
def test_series_probabilities_wrong_length_rejected(
    best_of, best_of_int, expected, location, delta
):
    # A series_probabilities vector one entry too short or too long is
    # rejected, in both the overall result and the ranked-veto entry,
    # for all three bo formats.
    artifact = _artifact_for_best_of(best_of, best_of_int)
    bad = [0.1] * (expected + delta)
    if location == "overall":
        artifact["fixtures"][0]["overall"]["series_probabilities"] = bad
    else:
        artifact["fixtures"][0]["top_vetos"][0]["series_probabilities"] = bad
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize(
    ("best_of", "best_of_int", "expected"),
    [("Bo1", 1, 2), ("Bo3", 3, 4), ("Bo5", 5, 6)],
)
def test_outcome_order_correct_length_validates(
    best_of, best_of_int, expected
):
    # outcome_order must be exactly best_of_int + 1 long; a
    # correct-length outcome_order validates for all three bo formats
    # (the if/then mapping for outcome_order is right, not just Bo3).
    artifact = _artifact_for_best_of(best_of, best_of_int)
    assert len(artifact["fixtures"][0]["outcome_order"]) == expected
    assert contract.validate_artifact(artifact) is None


@pytest.mark.parametrize(
    ("best_of", "best_of_int", "expected"),
    [("Bo1", 1, 2), ("Bo3", 3, 4), ("Bo5", 5, 6)],
)
@pytest.mark.parametrize("delta", [-1, 1])
def test_outcome_order_wrong_length_rejected(
    best_of, best_of_int, expected, delta
):
    # outcome_order is pinned to best_of_int + 1 in the schema itself
    # (not just via the scoreline_labels parity check): a vector one
    # entry short or long is rejected for all three bo formats even
    # when scoreline_labels is kept parallel to it, so the
    # positional-index chain is closed at the hoisted end.
    artifact = _artifact_for_best_of(best_of, best_of_int)
    fixture = artifact["fixtures"][0]
    bad = [[0, 0] for _ in range(expected + delta)]
    fixture["outcome_order"] = bad
    fixture["scoreline_labels"] = [str(i) for i in range(expected + delta)]
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_scoreline_labels_outcome_order_length_mismatch_rejected():
    # scoreline_labels must parallel outcome_order; JSON Schema cannot
    # express cross-field length parity, so validate_artifact checks it
    # in Python after schema validation. A mismatch (one label dropped)
    # is rejected with a clear error naming the field.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["scoreline_labels"] = ["2-0", "2-1", "1-2"]
    with pytest.raises(ValidationError, match="scoreline_labels"):
        contract.validate_artifact(artifact)


def test_wire_types_match_schema_field_sets():
    # Drift guard: each Python-side TypedDict's field set and required
    # keys must match its JSON-Schema definition's declared properties
    # and required list, so the two representations cannot silently
    # drift apart (mechanical cross-check, not manual review).
    schema = contract.load_schema()
    definitions = schema["definitions"]
    for wire_type, definition_name in contract.WIRE_TYPE_DEFINITIONS.items():
        node = definitions[definition_name]
        declared = set(node.get("properties", {}))
        required = set(node.get("required", []))
        assert set(wire_type.__annotations__) == declared, (
            f"{wire_type.__name__} field set {sorted(wire_type.__annotations__)} "
            f"drifts from schema {definition_name} properties {sorted(declared)}"
        )
        assert set(wire_type.__required_keys__) == required, (
            f"{wire_type.__name__} required keys "
            f"{sorted(wire_type.__required_keys__)} drift from schema "
            f"{definition_name} required {sorted(required)}"
        )


def test_veto_action_null_team_validates():
    # D4: a decider step may carry team: null / team_name: null (the
    # keys stay required); the widened ["string", "null"] type accepts
    # it, so a structurally teamless decider no longer fails.
    artifact = _maximal_artifact()
    artifact["fixtures"][0]["top_vetos"][0]["actions"][6] = _veto_action(
        step_index=6,
        action="decider",
        team=None,
        team_name=None,
        map_name="Sunset",
    )
    assert contract.validate_artifact(artifact) is None


def test_veto_action_missing_team_still_rejected():
    # D4 widened the value type, not the key: a veto action missing the
    # "team" key is still rejected (team stays in required).
    artifact = _maximal_artifact()
    del artifact["fixtures"][0]["top_vetos"][0]["actions"][0]["team"]
    with pytest.raises(ValidationError, match="'team' is a required property"):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize("action", ["ban", "pick"])
def test_veto_action_non_decider_null_team_rejected(action):
    # D4 null is legal only for the decider step: a ban or pick with
    # team: null / team_name: null is rejected by the VetoAction-level
    # if/then/else (an acting step must name its acting team).
    artifact = _maximal_artifact()
    artifact["fixtures"][0]["top_vetos"][0]["actions"][0] = _veto_action(
        step_index=0,
        action=action,
        team=None,
        team_name=None,
        map_name="Ascent",
    )
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_veto_action_non_string_non_null_team_rejected():
    # A non-string, non-null team (an int) is rejected — the widened
    # type is ["string", "null"], not a free-for-all.
    artifact = _maximal_artifact()
    artifact["fixtures"][0]["top_vetos"][0]["actions"][0]["team"] = 5
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_fixture_status_must_be_upcoming():
    # Every upcoming Fixture carries status: "upcoming" (schema const);
    # any other value is rejected.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["status"] = "completed"
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_completed_status_must_be_completed():
    # Every CompletedFixture carries status: "completed" (schema const).
    artifact = _maximal_artifact()
    artifact["results"][0]["status"] = "upcoming"
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_missing_results_rejected():
    # results is a required top-level Artifact array.
    artifact = _minimal_artifact()
    del artifact["results"]
    with pytest.raises(
        ValidationError, match="'results' is a required property"
    ):
        contract.validate_artifact(artifact)


def test_missing_contract_version_rejected():
    # contract_version is a required top-level Artifact integer.
    artifact = _minimal_artifact()
    del artifact["contract_version"]
    with pytest.raises(
        ValidationError, match="'contract_version' is a required property"
    ):
        contract.validate_artifact(artifact)


def test_completed_series_probabilities_wrong_length_rejected():
    # The CompletedFixture allOf pins forecast.overall.series_probabilities
    # to best_of_int + 1 (4 for this Bo3).
    artifact = _maximal_artifact()
    artifact["results"][0]["forecast"]["overall"][
        "series_probabilities"
    ] = [0.5, 0.5, 0.0]
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_completed_null_forecast_requires_reason():
    # A null forecast must carry a no_forecast_reason (D16).
    artifact = _maximal_artifact()
    record = artifact["results"][1]
    record["no_forecast_reason"] = None
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_completed_forecast_with_reason_rejected():
    # A present forecast must have no_forecast_reason null (D16).
    artifact = _maximal_artifact()
    record = artifact["results"][0]
    record["no_forecast_reason"] = "no_logged_forecast"
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_completed_comparison_without_forecast_rejected():
    # A null forecast must have a null comparison (D16).
    artifact = _maximal_artifact()
    record = artifact["results"][1]
    record["comparison"] = _completed_comparison()
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_completed_comparison_maps_length_mismatch_rejected():
    # comparison.maps must parallel result.maps (D16).
    artifact = _maximal_artifact()
    record = artifact["results"][0]
    record["comparison"]["maps"] = record["comparison"]["maps"][:1]
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_map_comparison_null_coupling_rejected():
    # forecast_source and the three probability fields must be all
    # null or all non-null; a lone null is rejected.
    artifact = _maximal_artifact()
    record = artifact["results"][0]
    record["comparison"]["maps"][0]["probabilities"] = None
    with pytest.raises(ValidationError, match="map_index 0"):
        contract.validate_artifact(artifact)
    artifact = _maximal_artifact()
    record = artifact["results"][0]
    record["comparison"]["maps"][0]["forecast_source"] = None
    with pytest.raises(ValidationError, match="map_index 0"):
        contract.validate_artifact(artifact)


def test_predicted_score_index_out_of_range_rejected():
    # predicted_score_index must index into outcome_order.
    artifact = _maximal_artifact()
    record = artifact["results"][0]
    record["comparison"]["predicted_score_index"] = 4
    with pytest.raises(ValidationError, match="out of range"):
        contract.validate_artifact(artifact)


def test_predicted_score_index_mismatch_rejected():
    # outcome_order[predicted_score_index] must equal the predicted
    # series score.
    artifact = _maximal_artifact()
    record = artifact["results"][0]
    record["comparison"]["predicted_score_index"] = 1
    with pytest.raises(ValidationError, match="predicted_series_score"):
        contract.validate_artifact(artifact)


def test_map_comparison_probabilities_length_rejected():
    # probabilities must hold exactly four numbers.
    artifact = _maximal_artifact()
    record = artifact["results"][0]
    record["comparison"]["maps"][0]["probabilities"] = [0.4, 0.3, 0.3]
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_duplicate_match_id_across_fixtures_and_results_rejected():
    # A match_id may not appear in both fixtures and results (D15).
    artifact = _maximal_artifact()
    artifact["results"][0]["match_id"] = "1"
    with pytest.raises(ValidationError, match="duplicate match_id"):
        contract.validate_artifact(artifact)


def test_result_veto_action_null_team_on_ban_validates():
    # ResultVetoAction deliberately has no decider-only null conditional:
    # a ban step with null team/name (an unresolved tag) is legal.
    record = _completed_fixture("c1", with_forecast=False)
    record["result"]["veto"] = [
        {
            "step_index": 0,
            "action": "ban",
            "map_name": "Ascent",
            "team": None,
            "team_name": None,
            "team_tag": "TA",
        }
    ]
    assert contract.validate_completed_fixture(record) is None


def test_no_forecast_reason_enum_matches_results_constant():
    # The schema enum (excluding the null entry) matches the Python
    # NO_FORECAST_REASONS tuple in order.
    from presentation import results

    schema = contract.load_schema()
    enum = schema["definitions"]["CompletedFixture"]["properties"][
        "no_forecast_reason"
    ]["enum"]
    assert tuple(x for x in enum if x is not None) == (
        results.NO_FORECAST_REASONS
    )


def test_veto_alignment_null_coupling_rejected():
    # veto_reference, veto_aligned_actions and veto_step_swapped must be
    # null together.
    base = _completed_fixture("c1", with_forecast=True, with_veto=True)
    for field, value in (
        ("veto_reference", None),
        ("veto_aligned_actions", None),
        ("veto_step_swapped", None),
    ):
        record = copy.deepcopy(base)
        record["comparison"][field] = value
        with pytest.raises(ValidationError, match="must be null together"):
            contract.validate_completed_fixture(record)


def test_veto_aligned_length_mismatch_rejected():
    # veto_aligned_actions and veto_step_swapped must match the
    # reference length.
    record = _completed_fixture(
        "c1", with_forecast=True, with_veto=True
    )
    record["comparison"]["veto_aligned_actions"].pop()
    record["comparison"]["veto_step_swapped"].pop()
    with pytest.raises(ValidationError, match="must have the same length"):
        contract.validate_completed_fixture(record)


def test_veto_swapped_unpaired_flag_rejected():
    # A stage's two positions must carry the same swap flag.
    record = _completed_fixture(
        "c1", with_forecast=True, with_veto=True
    )
    record["comparison"]["veto_step_swapped"][0] = True
    with pytest.raises(ValidationError, match="must share the same flag"):
        contract.validate_completed_fixture(record)


def test_veto_swapped_decider_rejected():
    # A swapped stage may not contain a decider step.
    record = _completed_fixture(
        "c1", with_forecast=True, with_veto=True
    )
    reference = [
        _veto_action(0, action="ban", map_name="Ascent"),
        _veto_action(
            1,
            action="decider",
            team=None,
            team_name=None,
            map_name="Bind",
        ),
    ]
    record["forecast"]["overall"]["greedy_veto"] = reference
    record["comparison"]["veto_aligned_actions"] = copy.deepcopy(
        reference
    )
    record["comparison"]["veto_step_swapped"] = [True, True]
    with pytest.raises(ValidationError, match="decider step"):
        contract.validate_completed_fixture(record)


def test_veto_aligned_not_permutation_of_reference_rejected():
    # aligned[i] must be a verbatim copy of reference[i] or its paired
    # partner.
    record = _completed_fixture(
        "c1", with_forecast=True, with_veto=True
    )
    record["comparison"]["veto_aligned_actions"][0]["map_name"] = (
        "Lotus"
    )
    with pytest.raises(ValidationError, match="does not equal"):
        contract.validate_completed_fixture(record)


def test_veto_aligned_valid_swap_accepted():
    # Swapping a real non-decider pair and setting both flags validates.
    record = _completed_fixture(
        "c1", with_forecast=True, with_veto=True
    )
    aligned = record["comparison"]["veto_aligned_actions"]
    reference = record["forecast"]["overall"]["greedy_veto"]
    aligned[0], aligned[1] = (
        copy.deepcopy(aligned[1]),
        copy.deepcopy(aligned[0]),
    )
    swapped = record["comparison"]["veto_step_swapped"]
    swapped[0] = swapped[1] = True
    assert aligned[0] == reference[1]
    assert aligned[1] == reference[0]
    assert contract.validate_completed_fixture(record) is None


def test_veto_alignment_top_veto_without_top_vetos_rejected():
    # veto_reference "top_veto" requires a non-empty top_vetos list.
    record = _completed_fixture(
        "c1", with_forecast=True, with_veto=True
    )
    record["comparison"]["veto_reference"] = "top_veto"
    with pytest.raises(ValidationError, match="top_vetos is empty"):
        contract.validate_completed_fixture(record)


def test_validate_completed_fixture_accepts_valid_record():
    # Both a forecast-carrying and a no-forecast completed record pass
    # validate_completed_fixture.
    assert contract.validate_completed_fixture(
        _completed_fixture("c1", with_forecast=True, with_veto=True)
    ) is None
    assert contract.validate_completed_fixture(
        _completed_fixture("c2", with_forecast=False)
    ) is None


def test_completed_results_scoreline_label_parity_enforced():
    # validate_artifact enforces scoreline_labels / outcome_order parity
    # on results records too, not only fixtures.
    artifact = _maximal_artifact()
    artifact["results"][0]["scoreline_labels"] = ["2-0", "2-1"]
    with pytest.raises(ValidationError, match="scoreline_labels"):
        contract.validate_artifact(artifact)


def test_team_v5_validates_with_null_identity():
    # v5: every Team key is required; an all-null identity validates
    # (null means identity not computed).
    artifact = _minimal_artifact()
    assert contract.validate_artifact(artifact) is None


def test_team_v5_validates_with_full_identity():
    # v5: a fully populated tag/logo/color pair validates.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["team_a"].update(
        {
            "tag": "SEN",
            "logo": "/logos/2.png",
            "color": {"light": "#e0202a", "dark": "#ff6b6b"},
        }
    )
    assert contract.validate_artifact(artifact) is None


def test_team_color_key_missing_rejected():
    # color is required-nullable: omitting the key is rejected.
    artifact = _minimal_artifact()
    del artifact["fixtures"][0]["team_a"]["color"]
    with pytest.raises(ValidationError, match="'color' is a required"):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize("bad_hex", ["#E0202A", "#f00", "#12345g"])
def test_team_color_bad_hex_rejected(bad_hex):
    # TeamColor hexes must be lowercase six-digit #rrggbb.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["team_a"]["color"] = {
        "light": bad_hex,
        "dark": "#ff6b6b",
    }
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize(
    "bad_logo",
    ["https://example.com/logos/2.png", "/logos/../x.png", "logos/2.png"],
)
def test_team_logo_bad_path_rejected(bad_logo):
    # logo must be a site path under /logos/ with a digit-only id.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["team_a"]["logo"] = bad_logo
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_team_empty_tag_rejected():
    # tag is a non-empty string when present (or null).
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["team_b"]["tag"] = ""
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_team_color_extra_key_rejected():
    # TeamColor closes additionalProperties.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["team_a"]["color"] = {
        "light": "#e0202a",
        "dark": "#ff6b6b",
        "extra": "nope",
    }
    with pytest.raises(ValidationError, match="Additional properties"):
        contract.validate_artifact(artifact)


def _event_summary(**overrides):
    """Build a valid v6 ``EventSummary`` dict for contract tests.

    Args:
        **overrides: Field values overriding the defaults.

    Returns:
        An ``EventSummary`` dict whose defaults describe a resolved
        current event with one fixture and no results.

    Raises:
        Nothing.
    """
    event = {
        "key": "9901",
        "event_id": 9901,
        "name": "Example Event",
        "kind": "regional",
        "region": "emea",
        "season": 2026,
        "status": "current",
        "first_match_at": "2026-08-28T12:00:00",
        "last_match_at": "2026-08-28T12:00:00",
        "n_fixtures": 1,
        "n_results": 0,
    }
    event.update(overrides)
    return event


def _home_window(**overrides):
    """Build a valid v6 ``HomeWindow`` dict for contract tests.

    Args:
        **overrides: Field values overriding the defaults.

    Returns:
        A ``HomeWindow`` dict describing the strict window with mode
        ``"window"`` and one match id.

    Raises:
        Nothing.
    """
    home = {
        "window_days": 7,
        "window_start": "2026-08-28T12:00:00",
        "window_end": "2026-09-04T12:00:00",
        "mode": "window",
        "match_ids": ["1"],
    }
    home.update(overrides)
    return home


def test_v6_validates_with_resolved_and_unresolved_events():
    # A v6 artifact carrying one resolved (numeric key) and one
    # unresolved (n- fallback key) event validates; event_id null is
    # accepted on the unresolved event and record.
    artifact = _maximal_artifact()
    artifact["fixtures"][1]["event_id"] = None
    artifact["fixtures"][1]["event_key"] = "n-example-dev-0123abcd"
    artifact["events"][0]["n_fixtures"] = 1
    artifact["events"][0]["status"] = "current"
    artifact["events"].append(
        _event_summary(
            key="n-example-dev-0123abcd",
            event_id=None,
            name="Example Dev",
            kind=None,
            region=None,
            season=None,
            status="upcoming",
            first_match_at="2026-08-28T12:00:00",
            last_match_at="2026-08-28T12:00:00",
            n_fixtures=1,
            n_results=0,
        )
    )
    assert contract.validate_artifact(artifact) is None


def test_v6_unresolved_event_id_null_accepted():
    # event_id: null is valid on an EventSummary and its records when
    # the key is an n- fallback key.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["event_id"] = None
    artifact["fixtures"][0]["event_key"] = "n-example-event-0123abcd"
    artifact["events"][0]["event_id"] = None
    artifact["events"][0]["key"] = "n-example-event-0123abcd"
    assert contract.validate_artifact(artifact) is None


@pytest.mark.parametrize(
    "missing",
    ["events", "home"],
)
def test_v6_missing_top_level_keys_rejected(missing):
    # events and home are required top-level v6 keys.
    artifact = _minimal_artifact()
    del artifact[missing]
    with pytest.raises(
        ValidationError, match=f"'{missing}' is a required property"
    ):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize("field", ["event_key", "in_home_window"])
def test_v6_fixture_new_fields_required(field):
    # Fixture.event_id/event_key/in_home_window are all required.
    artifact = _minimal_artifact()
    del artifact["fixtures"][0][field]
    with pytest.raises(
        ValidationError, match=f"'{field}' is a required property"
    ):
        contract.validate_artifact(artifact)


def test_v6_fixture_event_id_required():
    # Fixture.event_id is required (null allowed, missing not).
    artifact = _minimal_artifact()
    del artifact["fixtures"][0]["event_id"]
    with pytest.raises(
        ValidationError, match="'event_id' is a required property"
    ):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize("field", ["event_id", "event_key"])
def test_v6_result_new_fields_required(field):
    # CompletedFixture.event_id/event_key are required.
    artifact = _maximal_artifact()
    del artifact["results"][0][field]
    with pytest.raises(
        ValidationError, match=f"'{field}' is a required property"
    ):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize(
    ("target", "field", "bad"),
    [
        ("event", "status", "finished"),
        ("event", "kind", "invitational"),
        ("event", "region", "korea"),
        ("home", "mode", "later"),
    ],
)
def test_v6_new_enums_rejected(target, field, bad):
    # status/kind/region/mode are closed enums.
    artifact = _minimal_artifact()
    if target == "event":
        artifact["events"][0][field] = bad
    else:
        artifact["home"][field] = bad
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize(
    "bad_key",
    ["0", "abc", "n-", "n-foo", "N-FOO-0123ABCD", "0123abcd", "n--1234abcd"],
)
def test_v6_event_key_pattern_rejected(bad_key):
    # Event keys must match the resolved-id or fallback pattern.
    artifact = _minimal_artifact()
    artifact["events"][0]["key"] = bad_key
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_v6_event_key_pattern_rejected_on_record():
    # Record event_key uses the same pattern.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["event_key"] = "Bad Key"
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_v6_event_summary_extra_key_rejected():
    # EventSummary closes additionalProperties.
    artifact = _minimal_artifact()
    artifact["events"][0]["extra"] = 1
    with pytest.raises(ValidationError, match="Additional properties"):
        contract.validate_artifact(artifact)


def test_v6_home_window_extra_key_rejected():
    # HomeWindow closes additionalProperties.
    artifact = _minimal_artifact()
    artifact["home"]["extra"] = 1
    with pytest.raises(ValidationError, match="Additional properties"):
        contract.validate_artifact(artifact)


def test_v6_duplicate_event_key_rejected():
    # events[*].key must be unique.
    artifact = _maximal_artifact()
    artifact["events"].append(copy.deepcopy(artifact["events"][0]))
    with pytest.raises(ValidationError, match="duplicate event key"):
        contract.validate_artifact(artifact)


def test_v6_duplicate_event_id_rejected():
    # Non-null events[*].event_id must be unique.
    artifact = _maximal_artifact()
    artifact["events"].append(
        _event_summary(key="9902", event_id=9901)
    )
    with pytest.raises(ValidationError, match="duplicate event_id"):
        contract.validate_artifact(artifact)


def test_v6_event_key_must_equal_event_id():
    # A resolved event key must equal str(event_id).
    artifact = _maximal_artifact()
    artifact["events"][0]["key"] = "9902"
    with pytest.raises(ValidationError, match=r"str\(event_id\)"):
        contract.validate_artifact(artifact)


def test_v6_null_event_id_requires_n_prefix():
    # A null event_id requires an n- event key.
    artifact = _minimal_artifact()
    artifact["events"][0]["event_id"] = None
    artifact["fixtures"][0]["event_id"] = None
    with pytest.raises(ValidationError, match="start with 'n-'"):
        contract.validate_artifact(artifact)


def test_v6_record_event_key_missing_from_events_rejected():
    # Every record's event_key must name an event in events.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["event_key"] = "n-unknown-0123abcd"
    artifact["fixtures"][0]["event_id"] = None
    with pytest.raises(ValidationError, match="not listed in events"):
        contract.validate_artifact(artifact)


def test_v6_record_event_id_mismatch_rejected():
    # A record's event_id must equal its event's event_id.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["event_id"] = 9902
    with pytest.raises(ValidationError, match="event_id"):
        contract.validate_artifact(artifact)


def test_v6_event_wrong_counts_rejected():
    # n_fixtures/n_results must equal the actual record counts.
    artifact = _minimal_artifact()
    artifact["events"][0]["n_fixtures"] = 2
    with pytest.raises(ValidationError, match="declares n_fixtures"):
        contract.validate_artifact(artifact)


def test_v6_completed_event_with_fixtures_rejected():
    # completed => n_fixtures == 0 and n_results >= 1.
    artifact = _minimal_artifact()
    artifact["events"][0]["status"] = "completed"
    with pytest.raises(ValidationError, match="completed requires"):
        contract.validate_artifact(artifact)


def test_v6_upcoming_event_with_results_rejected():
    # upcoming => n_results == 0 and n_fixtures >= 1.
    artifact = _maximal_artifact()
    artifact["events"][0]["status"] = "upcoming"
    with pytest.raises(ValidationError, match="upcoming requires"):
        contract.validate_artifact(artifact)


def test_v6_empty_event_rejected():
    # An event with no fixtures and no results must not be listed.
    artifact = _maximal_artifact()
    artifact["events"].append(
        _event_summary(
            key="n-unused-0123abcd",
            event_id=None,
            n_fixtures=0,
            n_results=0,
        )
    )
    with pytest.raises(ValidationError, match="no fixtures or results"):
        contract.validate_artifact(artifact)


def test_v6_home_window_start_must_equal_generated_at():
    # home.window_start must be generated_at verbatim.
    artifact = _minimal_artifact()
    artifact["home"]["window_start"] = "2026-08-27T12:00:00"
    with pytest.raises(ValidationError, match="window_start"):
        contract.validate_artifact(artifact)


def test_v6_home_unknown_match_id_rejected():
    # home.match_ids must reference fixtures.
    artifact = _minimal_artifact()
    artifact["home"]["match_ids"] = ["999"]
    with pytest.raises(ValidationError, match="unknown fixture id"):
        contract.validate_artifact(artifact)


def test_v6_home_mode_window_flag_mismatch_rejected():
    # mode "window" iff some fixture has in_home_window true.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["in_home_window"] = False
    with pytest.raises(ValidationError, match="in_home_window"):
        contract.validate_artifact(artifact)


def test_v6_home_mode_window_ids_mismatch_rejected():
    # In window mode match_ids must equal the in-window fixture ids.
    artifact = _maximal_artifact()
    artifact["home"]["match_ids"] = ["1"]
    with pytest.raises(ValidationError, match="in_home_window true"):
        contract.validate_artifact(artifact)


def test_v6_home_mode_next_requires_ids():
    # mode "next" requires a non-empty match_ids list.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["in_home_window"] = False
    artifact["home"]["mode"] = "next"
    artifact["home"]["match_ids"] = []
    with pytest.raises(ValidationError, match="non-empty"):
        contract.validate_artifact(artifact)


def test_v6_home_mode_empty_requires_empty_ids():
    # mode "empty" requires an empty match_ids list.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["in_home_window"] = False
    artifact["home"]["mode"] = "empty"
    artifact["home"]["match_ids"] = ["1"]
    with pytest.raises(ValidationError, match="empty match_ids"):
        contract.validate_artifact(artifact)


def _data_backing(level="solid", matches_a=25, maps_a=30,
                  matches_b=25, maps_b=35):
    """Build a valid ``DataBacking`` dict for contract tests.

    Args:
        level: The claimed backing level.
        matches_a: Team A's completed match count.
        maps_a: Team A's completed map count.
        matches_b: Team B's completed match count.
        maps_b: Team B's completed map count.

    Returns:
        A ``DataBacking`` dict whose cold-start flags derive from the
        map counts.

    Raises:
        Nothing.
    """
    return {
        "level": level,
        "team_a": {
            "matches": matches_a,
            "maps": maps_a,
            "cold_start": maps_a == 0,
        },
        "team_b": {
            "matches": matches_b,
            "maps": maps_b,
            "cold_start": maps_b == 0,
        },
        "cold_start": maps_a == 0 or maps_b == 0,
    }


def test_v7_validates_with_non_null_and_null_data_backing():
    # A v7 artifact validates with a non-null data_backing on a fixture
    # and a forecast and null data_backing on the other records.
    artifact = _maximal_artifact()
    backing = _data_backing("solid", 25, 30, 30, 40)
    artifact["fixtures"][0]["data_backing"] = copy.deepcopy(backing)
    artifact["results"][0]["forecast"]["data_backing"] = copy.deepcopy(
        backing
    )
    assert contract.validate_artifact(artifact) is None
    assert artifact["fixtures"][1]["data_backing"] is None
    assert contract.validate_artifact(_minimal_artifact()) is None


@pytest.mark.parametrize("missing", ["display_levels"])
def test_v7_missing_display_levels_rejected(missing):
    # display_levels is a required top-level v7 key.
    artifact = _minimal_artifact()
    del artifact[missing]
    with pytest.raises(
        ValidationError, match="'display_levels' is a required property"
    ):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize("field", ["data_backing", "veto_impact"])
def test_v7_fixture_new_fields_required(field):
    # Fixture requires both new v7 keys.
    artifact = _minimal_artifact()
    del artifact["fixtures"][0][field]
    with pytest.raises(
        ValidationError, match=f"'{field}' is a required property"
    ):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize("field", ["data_backing", "veto_impact"])
def test_v7_forecast_new_fields_required(field):
    # Forecast requires both new v7 keys.
    artifact = _maximal_artifact()
    del artifact["results"][0]["forecast"][field]
    with pytest.raises(
        ValidationError, match=f"'{field}' is a required property"
    ):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize("location", ["fixture", "forecast"])
def test_v7_bad_veto_impact_enum_rejected(location):
    # veto_impact is a closed enum on fixtures and forecasts.
    artifact = _maximal_artifact()
    if location == "fixture":
        artifact["fixtures"][0]["veto_impact"] = "extreme"
    else:
        artifact["results"][0]["forecast"]["veto_impact"] = "extreme"
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize("location", ["fixture", "forecast"])
def test_v7_bad_data_backing_level_enum_rejected(location):
    # data_backing.level is a closed enum on fixtures and forecasts.
    artifact = _maximal_artifact()
    backing = _data_backing("solid", 25, 30, 30, 40)
    backing["level"] = "excellent"
    if location == "fixture":
        artifact["fixtures"][0]["data_backing"] = backing
    else:
        artifact["results"][0]["forecast"]["data_backing"] = backing
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize(
    ("target", "path", "key"),
    [
        ("data_backing", (), "extra"),
        ("team_a", ("team_a",), "extra"),
        ("display_levels", (), "extra"),
        ("data_backing_thresholds", ("data_backing",), "extra"),
        ("veto_impact_thresholds", ("veto_impact",), "extra"),
    ],
)
def test_v7_closed_objects_reject_extra_keys(target, path, key):
    # DataBacking, DataBackingSide and DisplayLevels (and its two inner
    # objects) all close additionalProperties.
    artifact = _maximal_artifact()
    if target == "data_backing":
        artifact["fixtures"][0]["data_backing"] = _data_backing()
        node = artifact["fixtures"][0]["data_backing"]
    elif target == "team_a":
        artifact["fixtures"][0]["data_backing"] = _data_backing()
        node = artifact["fixtures"][0]["data_backing"]["team_a"]
    else:
        node = artifact["display_levels"]
        for step in path:
            node = node[step]
    node[key] = "nope"
    with pytest.raises(ValidationError, match="Additional properties"):
        contract.validate_artifact(artifact)


@pytest.mark.parametrize(
    ("matches_a", "maps_a"),
    [(-1, 0), (1, -1)],
)
def test_v7_negative_counts_rejected(matches_a, maps_a):
    # DataBackingSide counts are non-negative integers.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["data_backing"] = _data_backing(
        "no_history", matches_a, maps_a, 0, 0
    )
    artifact["fixtures"][0]["veto_impact"] = "high"
    with pytest.raises(ValidationError):
        contract.validate_artifact(artifact)


def test_v7_thresholds_out_of_order_rejected():
    # D8 rule 1: moderate_from must be less than high_from.
    artifact = _minimal_artifact()
    artifact["display_levels"]["veto_impact"]["moderate_from"] = 0.5
    artifact["display_levels"]["veto_impact"]["high_from"] = 0.4
    with pytest.raises(ValidationError, match="moderate_from"):
        contract.validate_artifact(artifact)


def test_v7_fixture_veto_impact_inconsistent_rejected():
    # D8 rule 2: a fixture's veto_impact must match its mean_band_width.
    artifact = _minimal_artifact()
    artifact["fixtures"][0]["overall"]["veto_sensitivity"][
        "mean_band_width"
    ] = 0.01
    artifact["fixtures"][0]["veto_impact"] = "high"
    with pytest.raises(
        ValidationError, match="veto_impact is 'high'"
    ):
        contract.validate_artifact(artifact)


def test_v7_forecast_veto_impact_inconsistent_rejected():
    # D8 rule 2: a forecast's veto_impact must match its mean_band_width.
    artifact = _maximal_artifact()
    forecast = artifact["results"][0]["forecast"]
    forecast["overall"]["veto_sensitivity"]["mean_band_width"] = 0.01
    forecast["veto_impact"] = "high"
    with pytest.raises(
        ValidationError, match="forecast: veto_impact"
    ):
        contract.validate_artifact(artifact)


def test_v7_veto_impact_boundary_is_moderate():
    # D8 boundary: mean_band_width equal to moderate_from is moderate.
    artifact = _minimal_artifact()
    threshold = artifact["display_levels"]["veto_impact"][
        "moderate_from"
    ]
    artifact["fixtures"][0]["overall"]["veto_sensitivity"][
        "mean_band_width"
    ] = threshold
    artifact["fixtures"][0]["veto_impact"] = "moderate"
    assert contract.validate_artifact(artifact) is None


def test_v7_side_cold_start_wrong_rejected():
    # D8 rule 3: each side's cold_start equals maps == 0.
    artifact = _minimal_artifact()
    backing = _data_backing("limited", 5, 10, 5, 10)
    backing["team_a"]["cold_start"] = True
    artifact["fixtures"][0]["data_backing"] = backing
    with pytest.raises(ValidationError, match="cold_start"):
        contract.validate_artifact(artifact)


def test_v7_matches_zero_with_maps_rejected():
    # D8 rule 3: maps must be 0 whenever matches is 0.
    artifact = _minimal_artifact()
    backing = _data_backing("limited", 5, 10, 0, 4)
    artifact["fixtures"][0]["data_backing"] = backing
    with pytest.raises(ValidationError, match="matches 0"):
        contract.validate_artifact(artifact)


def test_v7_top_level_cold_start_wrong_rejected():
    # D8 rule 3: top-level cold_start is the OR of both sides.
    artifact = _minimal_artifact()
    backing = _data_backing("no_history", 4, 0, 5, 10)
    backing["cold_start"] = False
    artifact["fixtures"][0]["data_backing"] = backing
    with pytest.raises(ValidationError, match="OR of the sides"):
        contract.validate_artifact(artifact)


def test_v7_backing_level_inconsistent_rejected():
    # D8 rule 3: level must match the classifier under the shipped
    # limited_below_maps threshold.
    artifact = _minimal_artifact()
    limit = artifact["display_levels"]["data_backing"][
        "limited_below_maps"
    ]
    backing = _data_backing("solid", 5, limit - 1, 30, 50)
    artifact["fixtures"][0]["data_backing"] = backing
    with pytest.raises(ValidationError, match="data_backing.level"):
        contract.validate_artifact(artifact)
