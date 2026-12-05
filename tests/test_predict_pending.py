"""Tests for P17b future-fixture prediction (drivers/predict.py).

The D1 leakage proof: the pending-placeholder row
``drivers.predict._matches_with_pending_fixture`` appends is dated
exactly ``as_of_date``, so it must be invisible to every strict ``<``
as-of history feature while making the two exact-date lookups (the
Stage-2 ``event_stage`` match resolution in ``models._shared`` and the
Stage-1 ``_resolve_opponent_id`` copies in both conditional-logit
modules) resolve. The invariance test builds the same feature vector
from a real match row and from the placeholder row and asserts
bit-exact equality (and that the two opponent lookups agree), and a
``skipif``-guarded slow test covers the real-v1 path (skipping locally
where no parquet tables are present).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import predict as pred
from models import _shared, conditional_logit_ban, conditional_logit_pick
from tests._shared import _real_v1_available

# The map pool the invariance test queries: the two maps present in the
# synthetic league plus one zero-history map, so the placeholder's
# invisibility to as-of features is checked for both cases.
_PENDING_POOL = ("Haven", "Bind", "Split")

# Column headers of the maps table the round-detail substrate reads
# (copied from tests/test_build_feature_matrix.py, which is not
# importable sideways without a test-to-test import).
_HALF_COLS = {
    "team1_first_half_rounds": 0.0,
    "team1_second_half_rounds": 0.0,
    "team2_first_half_rounds": 0.0,
    "team2_second_half_rounds": 0.0,
}


def _matches_df(rows):
    """Build a matches table with the full column set the 13 features read.

    Args:
        rows: A list of dicts, one per match, carrying the keys in the
            column set below.

    Returns:
        A ``pandas.DataFrame`` with the full matches column set.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is).
    """
    return pd.DataFrame(
        rows,
        columns=[
            "match_id", "date", "team1_id", "team2_id", "team1_name",
            "team2_name", "event_name", "status",
        ],
    )


def _maps_df(rows):
    """Build a maps table with the full column set the 13 features read.

    Args:
        rows: A list of dicts, one per map.

    Returns:
        A ``pandas.DataFrame`` with the full maps column set.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is).
    """
    return pd.DataFrame(
        rows,
        columns=[
            "match_id", "map_index", "map_name", "team1_score",
            "team2_score", "winner", "team1_first_half_rounds",
            "team1_second_half_rounds", "team1_atk_rounds",
            "team1_def_rounds", "team2_first_half_rounds",
            "team2_second_half_rounds", "team2_atk_rounds",
            "team2_def_rounds",
        ],
    )


def _pms_df(rows):
    """Build a player_map_stats table with the columns the features read.

    Args:
        rows: A list of dicts, one per player-map row.

    Returns:
        A ``pandas.DataFrame`` with the pms column set.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is).
    """
    return pd.DataFrame(
        rows,
        columns=[
            "match_id", "map_index", "player_name", "team_name", "rating",
            "acs", "first_kills", "first_deaths",
        ],
    )


def _regulation_map_row(
    match_id, map_index, map_name, t1_id, t2_id, t1_name, t2_name, date,
    t1_score, t2_score, winner, t1_atk, t1_def, t2_atk, t2_def,
):
    """Build one internally-valid regulation map dict (scores + rounds).

    Enforces ``round_detail``'s validation invariants by construction:
    per side ``atk + def == score`` and the opposing-side pairings each
    lie in ``[0, 12]`` and sum to the map total.

    Args:
        match_id: The match id.
        map_index: The 0-based map index within the match.
        map_name: The map name (title-cased).
        t1_id: The team1 side's id.
        t2_id: The team2 side's id.
        t1_name: The team1 side's display name.
        t2_name: The team2 side's display name.
        date: The match's ISO date string.
        t1_score: Rounds won by team1.
        t2_score: Rounds won by team2.
        winner: The finished-map winner marker (non-null).
        t1_atk: Team1's regulation attack-round wins.
        t1_def: Team1's regulation defence-round wins.
        t2_atk: Team2's regulation attack-round wins.
        t2_def: Team2's regulation defence-round wins.

    Returns:
        A dict with the full maps column set, ready for :func:`_maps_df`.

    Raises:
        ValueError: If the map's per-side sums or pairing bounds fail.
    """
    if t1_atk + t1_def != t1_score or t2_atk + t2_def != t2_score:
        raise ValueError("map per-side atk+def must equal the side's score")
    pairing1 = t1_atk + t2_def
    pairing2 = t1_def + t2_atk
    if not (0 <= pairing1 <= 12 and 0 <= pairing2 <= 12):
        raise ValueError("map opposing-side pairings must lie in [0, 12]")
    if pairing1 + pairing2 != t1_score + t2_score:
        raise ValueError("map pairings must partition the map's rounds")
    row = {
        "match_id": match_id,
        "map_index": map_index,
        "map_name": map_name,
        "team1_score": t1_score,
        "team2_score": t2_score,
        "winner": winner,
        "team1_atk_rounds": t1_atk,
        "team1_def_rounds": t1_def,
        "team2_atk_rounds": t2_atk,
        "team2_def_rounds": t2_def,
    }
    row.update(_HALF_COLS)
    return row


def _pending_league():
    """Build a three-match synthetic league with a Stage-2 A-B target.

    Two earlier matches give A and B as-of history (``m1`` A-C at
    ``d0``, ``m2`` B-C at ``d1``), and ``m3`` is the target A-B match
    at ``d2`` with ``event_name`` ``"VCT 2026: EMEA Stage 2"`` — the
    row the invariance test strips and then re-adds as a placeholder.

    Returns:
        A ``(matches_df, maps_df, pms_df, target_date, target_event)``
        tuple; ``matches_df``/``maps_df``/``pms_df`` carry the full
        column set the 13 features read, ``target_date`` is ``d2`` and
        ``target_event`` is the target's ``event_name``.

    Raises:
        Nothing.
    """
    d0 = "2026-01-01T10:00:00"
    d1 = "2026-01-03T10:00:00"
    d2 = "2026-01-05T10:00:00"
    target_event = "VCT 2026: EMEA Stage 2"
    matches_rows = [
        {"match_id": "m1", "date": d0, "team1_id": "A", "team2_id": "C",
         "team1_name": "Alpha", "team2_name": "Gamma",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        {"match_id": "m2", "date": d1, "team1_id": "B", "team2_id": "C",
         "team1_name": "Beta", "team2_name": "Gamma",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        {"match_id": "m3", "date": d2, "team1_id": "A", "team2_id": "B",
         "team1_name": "Alpha", "team2_name": "Beta",
         "event_name": target_event, "status": "completed"},
    ]
    matches_df = _matches_df(matches_rows)
    maps_rows = [
        _regulation_map_row("m1", 0, "Haven", "A", "C", "Alpha", "Gamma",
                            d0, 13, 8, "A", 7, 6, 3, 5),
        _regulation_map_row("m2", 0, "Bind", "B", "C", "Beta", "Gamma",
                            d1, 13, 8, "B", 7, 6, 3, 5),
        _regulation_map_row("m3", 0, "Haven", "A", "B", "Alpha", "Beta",
                            d2, 13, 9, "A", 7, 6, 4, 5),
    ]
    maps_df = _maps_df(maps_rows)
    pms_rows = [
        {"match_id": "m1", "map_index": 0, "player_name": "pa1",
         "team_name": "Alpha", "rating": 1.10, "acs": 220.0,
         "first_kills": 11, "first_deaths": 10},
        {"match_id": "m1", "map_index": 0, "player_name": "pc1",
         "team_name": "Gamma", "rating": 0.90, "acs": 160.0,
         "first_kills": 10, "first_deaths": 11},
        {"match_id": "m2", "map_index": 0, "player_name": "pb1",
         "team_name": "Beta", "rating": 1.05, "acs": 190.0,
         "first_kills": 9, "first_deaths": 12},
        {"match_id": "m2", "map_index": 0, "player_name": "pc2",
         "team_name": "Gamma", "rating": 0.92, "acs": 170.0,
         "first_kills": 12, "first_deaths": 9},
        {"match_id": "m3", "map_index": 0, "player_name": "pa2",
         "team_name": "Alpha", "rating": 1.08, "acs": 210.0,
         "first_kills": 8, "first_deaths": 7},
        {"match_id": "m3", "map_index": 0, "player_name": "pb2",
         "team_name": "Beta", "rating": 0.95, "acs": 180.0,
         "first_kills": 7, "first_deaths": 8},
    ]
    pms_df = _pms_df(pms_rows)
    return matches_df, maps_df, pms_df, d2, target_event


def test_pending_fixture_feature_vector_invariance():
    # P17b (D1) invariance proof (plan#4): for every map in the pool,
    # build_feature_vector on the full table (with the real Stage-2
    # A-B row) is bit-exact equal to build_feature_vector on the
    # stripped table augmented with the placeholder row — the
    # placeholder is dated exactly as-of and therefore invisible to
    # every strict "<" history feature, while event_stage still
    # resolves to 2. Without the helper the stripped table raises the
    # _match_id_for ValueError, proving the test exercises the blocker.
    matches_df, maps_df, pms_df, target_date, target_event = (
        _pending_league()
    )
    stripped = matches_df[matches_df["match_id"] != "m3"].copy()
    augmented = pred._matches_with_pending_fixture(
        stripped, "A", "B", "Bo3", target_date, target_event
    )

    for map_name in _PENDING_POOL:
        full_vector = _shared.build_feature_vector(
            "A", "B", map_name, target_date, matches_df, maps_df, pms_df
        )
        pending_vector = _shared.build_feature_vector(
            "A", "B", map_name, target_date, augmented, maps_df, pms_df
        )
        assert np.array_equal(full_vector, pending_vector)
        stage_index = _shared.FEATURE_NAMES.index("event_stage")
        assert full_vector[stage_index] == 2.0

    # The two opponent lookups agree between full and augmented.
    for acting in ("A", "B"):
        assert conditional_logit_ban._resolve_opponent_id(
            acting, target_date, augmented
        ) == conditional_logit_ban._resolve_opponent_id(
            acting, target_date, matches_df
        )
        assert conditional_logit_pick._resolve_opponent_id(
            acting, target_date, augmented
        ) == conditional_logit_pick._resolve_opponent_id(
            acting, target_date, matches_df
        )
    assert (
        conditional_logit_ban._resolve_opponent_id(
            "A", target_date, augmented
        )
        == "B"
    )
    assert (
        conditional_logit_pick._resolve_opponent_id(
            "B", target_date, augmented
        )
        == "A"
    )

    # Without the helper, the stripped table has no A-B row at the
    # target date, so build_feature_vector raises the lookup ValueError.
    with pytest.raises(ValueError, match="event-stage match_id"):
        _shared.build_feature_vector(
            "A", "B", "Haven", target_date, stripped, maps_df, pms_df
        )


def _real_v1_available_with_artifacts():
    """Report whether the real v1 tables and fitted artifacts exist.

    The skip guard for the P17b real-v1 test: the materialised v1
    tables (via :func:`tests._shared._real_v1_available`) plus the four
    fitted artifacts ``make_predictor`` loads — the ordinal,
    temperature-scaling and ban/pick conditional-logit model JSON
    files. Without the artifact half, a checkout holding the parquet
    tables but not the fitted models would raise ``FileNotFoundError``
    from ``make_predictor`` instead of skipping cleanly.

    Returns:
        A bool: ``True`` iff every required ``data/v1`` file exists.

    Raises:
        Nothing.
    """
    return _real_v1_available() and all(
        Path(f"data/v1/{name}").exists()
        for name in (
            "ordinal_logit_model.json",
            "temperature_scaling_model.json",
            "conditional_logit_ban_model.json",
            "conditional_logit_pick_model.json",
        )
    )


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_v1_available_with_artifacts(),
    reason="real v1 tables/artifacts not present",
)
def test_real_v1_pending_fixture_matches_anchor_and_extends(monkeypatch):
    # P17b real-v1 (plan#6): removing the most recent completed match's
    # row and predicting it via event_name must reproduce the real-row
    # prediction exactly (the placeholder is leakage-invisible), and a
    # no-row as-of one day later must still produce a well-formed
    # result. n_samples=2 and bootstrap_models=() keep it fast and
    # deterministic.
    matches_df = pred.evaluate.load_matches_table(Path("data"), "v1")
    anchor = matches_df[
        matches_df["best_of"].isin(("Bo1", "Bo3", "Bo5"))
        & (matches_df["status"] == "completed")
    ].sort_values("date").iloc[-1]
    anchor_event = str(anchor["event_name"])
    anchor_date = str(anchor["date"])
    team_a = str(anchor["team1_id"])
    team_b = str(anchor["team2_id"])
    best_of = str(anchor["best_of"])

    predictor_full = pred.make_predictor(
        "data", "v1", n_samples=2, seed=2026, ci_level=0.9,
        bootstrap_models=(),
    )
    full_result = predictor_full(
        team_a, team_b, best_of, None, anchor_date, event_name=None
    )

    stripped = matches_df[matches_df["match_id"] != anchor["match_id"]].copy()
    monkeypatch.setattr(
        pred.evaluate,
        "load_matches_table",
        lambda output_dir, version: stripped,
    )
    predictor_stripped = pred.make_predictor(
        "data", "v1", n_samples=2, seed=2026, ci_level=0.9,
        bootstrap_models=(),
    )
    pending_result = predictor_stripped(
        team_a, team_b, best_of, None, anchor_date, event_name=anchor_event
    )
    assert pending_result.to_dict() == full_result.to_dict()

    next_day = (
        pd.Timestamp(anchor_date) + pd.Timedelta(days=1)
    ).isoformat()
    extended = predictor_stripped(
        team_a, team_b, best_of, None, next_day, event_name=anchor_event
    )
    assert len(extended.per_map) == len(full_result.per_map)
    for entry in extended.per_map:
        assert sum(entry.probabilities) == pytest.approx(1.0)
        assert all(0.0 <= p <= 1.0 for p in entry.probabilities)
    assert sum(extended.series.probabilities) == pytest.approx(1.0)
