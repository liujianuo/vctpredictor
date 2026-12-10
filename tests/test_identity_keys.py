"""Tests for ``drivers.identity_keys`` (M43d2) and the feature loader.

All synthetic: small matches/identity/maps frames built inline, then the
pure helpers or the loader are exercised.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from drivers import evaluate, identity_keys, predict
from features import elo
from tests._shared import write_identity_table_1to1
from utils import asof

TABLE_COLUMNS = (
    "match_id", "side", "team_id", "team_name",
    "team_identity_id", "decision", "retained",
)


def _matches(rows):
    """Build a raw matches DataFrame from dict rows.

    Args:
        rows: A list of dicts with match_id, date, team1_id, team1_name,
            team2_id, team2_name.

    Returns:
        The matches DataFrame.

    Raises:
        Nothing.
    """
    return pd.DataFrame(rows)


def _identities(rows):
    """Build a team_identities DataFrame from dict rows.

    Args:
        rows: A list of dicts with match_id, side, team_id, team_name,
            team_identity_id (and optional decision/retained).

    Returns:
        The identities DataFrame.

    Raises:
        Nothing.
    """
    for row in rows:
        row.setdefault("decision", "new")
        row.setdefault("retained", None)
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def test_rekey_1to1_is_frame_equal(tmp_path):
    # 1:1 identities collapse to the page id, so rekey is the identity.
    matches = _matches(
        [
            {"match_id": "m1", "date": "2026-01-01", "team1_id": "p1",
             "team1_name": "Alpha", "team2_id": "p2", "team2_name": "Beta"},
            {"match_id": "m2", "date": "2026-01-08", "team1_id": "p1",
             "team1_name": "Alpha", "team2_id": "p2", "team2_name": "Beta"},
        ]
    )
    identities = _identities(
        [
            {"match_id": "m1", "side": 1, "team_id": "p1",
             "team_name": "Alpha", "team_identity_id": "identity-p1"},
            {"match_id": "m1", "side": 2, "team_id": "p2",
             "team_name": "Beta", "team_identity_id": "identity-p2"},
            {"match_id": "m2", "side": 1, "team_id": "p1",
             "team_name": "Alpha", "team_identity_id": "identity-p1"},
            {"match_id": "m2", "side": 2, "team_id": "p2",
             "team_name": "Beta", "team_identity_id": "identity-p2"},
        ]
    )
    rekeyed = identity_keys.rekey_matches(matches, identities)
    pd.testing.assert_frame_equal(rekeyed, matches)

    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True)
    matches.to_parquet(version_dir / "matches.parquet", index=False)
    write_identity_table_1to1(version_dir, matches)
    loaded = evaluate.load_feature_matches_table(tmp_path, "v1")
    pd.testing.assert_frame_equal(loaded, evaluate.load_matches_table(
        tmp_path, "v1"
    ))


def test_rebrand_keeps_one_at_key(tmp_path):
    # One identity across pages p1 then p2: both rows carry the @ key,
    # so Elo continues across the rebrand instead of resetting.
    matches = _matches(
        [
            {"match_id": "m1", "date": "2026-01-01", "team1_id": "p1",
             "team1_name": "Alpha", "team2_id": "q", "team2_name": "Beta"},
            {"match_id": "m2", "date": "2026-01-08", "team1_id": "p2",
             "team1_name": "Alpha Reborn", "team2_id": "q",
             "team2_name": "Beta"},
        ]
    )
    identities = _identities(
        [
            {"match_id": "m1", "side": 1, "team_id": "p1",
             "team_name": "Alpha", "team_identity_id": "p1@m1"},
            {"match_id": "m1", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
            {"match_id": "m2", "side": 1, "team_id": "p2",
             "team_name": "Alpha Reborn", "team_identity_id": "p1@m1"},
            {"match_id": "m2", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
        ]
    )
    rekeyed = identity_keys.rekey_matches(matches, identities)
    assert list(rekeyed["team1_id"]) == ["p1@m1", "p1@m1"]

    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True)
    matches.to_parquet(version_dir / "matches.parquet", index=False)
    identities.to_parquet(
        version_dir / "team_identities.parquet", index=False
    )
    loaded = evaluate.load_feature_matches_table(tmp_path, "v1")
    assert list(loaded["team1_id"]) == ["p1@m1", "p1@m1"]


def test_teardown_gets_distinct_keys():
    # Page p hosts identity i1 then i2: the two eras get distinct keys.
    matches = _matches(
        [
            {"match_id": "m1", "date": "2026-01-01", "team1_id": "p",
             "team1_name": "Alpha", "team2_id": "q", "team2_name": "Beta"},
            {"match_id": "m2", "date": "2026-01-08", "team1_id": "p",
             "team1_name": "Alpha", "team2_id": "q", "team2_name": "Beta"},
        ]
    )
    identities = _identities(
        [
            {"match_id": "m1", "side": 1, "team_id": "p",
             "team_name": "Alpha", "team_identity_id": "p@m1"},
            {"match_id": "m1", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
            {"match_id": "m2", "side": 1, "team_id": "p",
             "team_name": "Alpha", "team_identity_id": "p@m2"},
            {"match_id": "m2", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
        ]
    )
    rekeyed = identity_keys.rekey_matches(matches, identities)
    assert list(rekeyed["team1_id"]) == ["p@m1", "p@m2"]


def test_validation_errors(tmp_path):
    # D4: a missing table, a missing side, an extra match_id and a
    # team_id mismatch all fail loudly.
    matches = _matches(
        [{"match_id": "m1", "date": "2026-01-01", "team1_id": "p1",
          "team1_name": "Alpha", "team2_id": "p2", "team2_name": "Beta"}]
    )
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True)
    matches.to_parquet(version_dir / "matches.parquet", index=False)

    with pytest.raises(FileNotFoundError, match="resolve_identities"):
        evaluate.load_feature_matches_table(tmp_path, "v1")

    identities = _identities(
        [{"match_id": "m1", "side": 1, "team_id": "p1",
          "team_name": "Alpha", "team_identity_id": "identity-p1"}]
    )
    identities.to_parquet(
        version_dir / "team_identities.parquet", index=False
    )
    with pytest.raises(ValueError, match="missing row"):
        evaluate.load_feature_matches_table(tmp_path, "v1")

    identities = _identities(
        [
            {"match_id": "m1", "side": 1, "team_id": "p1",
             "team_name": "Alpha", "team_identity_id": "identity-p1"},
            {"match_id": "m1", "side": 2, "team_id": "p2",
             "team_name": "Beta", "team_identity_id": "identity-p2"},
            {"match_id": "m9", "side": 1, "team_id": "p9",
             "team_name": "X", "team_identity_id": "identity-p9"},
        ]
    )
    identities.to_parquet(
        version_dir / "team_identities.parquet", index=False
    )
    with pytest.raises(ValueError, match="extra match_id"):
        evaluate.load_feature_matches_table(tmp_path, "v1")

    identities = _identities(
        [
            {"match_id": "m1", "side": 1, "team_id": "wrong",
             "team_name": "Alpha", "team_identity_id": "identity-p1"},
            {"match_id": "m1", "side": 2, "team_id": "p2",
             "team_name": "Beta", "team_identity_id": "identity-p2"},
        ]
    )
    identities.to_parquet(
        version_dir / "team_identities.parquet", index=False
    )
    with pytest.raises(ValueError, match="mismatch"):
        evaluate.load_feature_matches_table(tmp_path, "v1")


def test_page_key_mapping_rules():
    # D5: same-date wins; otherwise latest strictly-before; otherwise
    # unchanged; equal dates tie-break by match_id.
    matches = _matches(
        [
            {"match_id": "m1", "date": "2026-01-01", "team1_id": "p1",
             "team1_name": "Alpha", "team2_id": "q", "team2_name": "Beta"},
            {"match_id": "m2", "date": "2026-01-08", "team1_id": "p2",
             "team1_name": "Alpha", "team2_id": "q", "team2_name": "Beta"},
        ]
    )
    identities = _identities(
        [
            {"match_id": "m1", "side": 1, "team_id": "p1",
             "team_name": "Alpha", "team_identity_id": "i1"},
            {"match_id": "m1", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
            {"match_id": "m2", "side": 1, "team_id": "p2",
             "team_name": "Alpha", "team_identity_id": "i1"},
            {"match_id": "m2", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
        ]
    )
    lookup = identity_keys.build_page_key_lookup(matches, identities)

    # same-date: p1 on 2026-01-01 -> i1
    assert (
        identity_keys.feature_key_for_page("p1", "2026-01-01", lookup)
        == "i1"
    )
    # latest strictly before 2026-01-08: p1 -> i1 (from m1)
    assert (
        identity_keys.feature_key_for_page("p1", "2026-01-08", lookup)
        == "i1"
    )
    # p2 before its first match (no history) -> unchanged
    assert (
        identity_keys.feature_key_for_page("p2", "2026-01-01", lookup)
        == "p2"
    )
    # p2 on its own date -> i1
    assert (
        identity_keys.feature_key_for_page("p2", "2026-01-08", lookup)
        == "i1"
    )


def _write_rebrand_dataset(tmp_path):
    """Write a rebrand (P1->P2) dataset to ``tmp_path/v1``.

    Returns ``(matches, identities, pool)``.

    Args:
        tmp_path: The pytest tmp dir.

    Returns:
        The matches and identities DataFrames and a 7-map pool list.

    Raises:
        OSError: If a parquet file cannot be written.
    """
    pool = ["Ascent", "Bind", "Fracture", "Haven", "Lotus", "Pearl", "Split"]
    matches = _matches(
        [
            {"match_id": "m1", "date": "2026-01-01", "team1_id": "p1",
             "team1_name": "Alpha", "team2_id": "q", "team2_name": "Beta"},
            {"match_id": "m2", "date": "2026-01-08", "team1_id": "p2",
             "team1_name": "Alpha Reborn", "team2_id": "q",
             "team2_name": "Beta"},
        ]
    )
    identities = _identities(
        [
            {"match_id": "m1", "side": 1, "team_id": "p1",
             "team_name": "Alpha", "team_identity_id": "p1@m1"},
            {"match_id": "m1", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
            {"match_id": "m2", "side": 1, "team_id": "p2",
             "team_name": "Alpha Reborn", "team_identity_id": "p1@m1"},
            {"match_id": "m2", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
        ]
    )
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True)
    matches.to_parquet(version_dir / "matches.parquet", index=False)
    identities.to_parquet(
        version_dir / "team_identities.parquet", index=False
    )
    pd.DataFrame(
        columns=["match_id", "map_index", "player_id", "team_name"]
    ).to_parquet(
        version_dir / "player_map_stats.parquet", index=False
    )
    pd.DataFrame(
        columns=["map_name", "team1_score", "team2_score"]
    ).to_parquet(
        version_dir / "maps.parquet", index=False
    )
    return matches, identities, pool


def test_predictor_maps_page_to_identity_key(tmp_path, monkeypatch):
    # The predictor maps a queried page id to its identity key: a P2
    # query after the rebrand reaches the stage callables with the
    # identity's @ key, not the raw page id.
    _matches, _identities, pool = _write_rebrand_dataset(tmp_path)
    recorded = []

    def map_model_fn(team_a, team_b, map_name, as_of_date, matches_df, pms_df):
        recorded.append((team_a, team_b))
        return (0.25, 0.25, 0.25, 0.25)

    def step_stub(
        acting_team_id, action, remaining_maps, date, matches_df, maps_df
    ):
        probs = [0.0] * len(remaining_maps)
        probs[0] = 0.6
        if len(remaining_maps) > 1:
            probs[1] = 0.4
        return probs

    def win_rate(team_id, map_name, date, matches_df, maps_df, k):
        return SimpleNamespace(
            wins=5, games=10, prior=0.5, raw_rate=0.5,
            alpha=10.0, beta=10.0, mean=0.5, variance=0.01,
        )

    monkeypatch.setitem(
        predict.evaluate.MODEL_REGISTRY,
        predict._TEMPERATURE_MAP_MODEL_KEY,
        lambda output_dir, version: map_model_fn,
    )
    monkeypatch.setattr(
        predict, "_load_veto_models", lambda output_dir, version: (None, None)
    )
    monkeypatch.setattr(
        predict.conditional_logit_ban,
        "make_veto_step_predictor_fn",
        lambda model: step_stub,
    )
    monkeypatch.setattr(
        predict.conditional_logit_pick,
        "make_veto_step_predictor_fn",
        lambda model: step_stub,
    )
    monkeypatch.setattr(
        predict.map_win_rate, "team_map_win_rate", win_rate
    )

    top_vetos = predict.make_top_vetos_fn(
        tmp_path, "v1", ci_level=0.9, bootstrap_models=()
    )
    top_vetos("p2", "q", "Bo3", pool, "2026-01-08T00:00:00", n=2)
    assert recorded
    assert all(team_a == "p1@m1" for team_a, _team_b in recorded)


def test_rebrand_elo_continues():
    # The re-keyed frame lets Elo continue across a rebrand: the
    # post-rebrand rating differs from the initial rating.
    matches = _matches(
        [
            {"match_id": "m1", "date": "2026-01-01", "status": "completed",
             "team1_id": "p1", "team1_name": "Alpha", "team2_id": "q",
             "team2_name": "Beta"},
            {"match_id": "m2", "date": "2026-01-08", "status": "completed",
             "team1_id": "p2", "team1_name": "Alpha Reborn", "team2_id": "q",
             "team2_name": "Beta"},
        ]
    )
    identities = _identities(
        [
            {"match_id": "m1", "side": 1, "team_id": "p1",
             "team_name": "Alpha", "team_identity_id": "p1@m1"},
            {"match_id": "m1", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
            {"match_id": "m2", "side": 1, "team_id": "p2",
             "team_name": "Alpha Reborn", "team_identity_id": "p1@m1"},
            {"match_id": "m2", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
        ]
    )
    maps_df = pd.DataFrame(
        [
            {"match_id": "m1", "map_index": 0, "winner": "Alpha",
             "team1_score": 13, "team2_score": 11},
        ]
    )
    rekeyed = identity_keys.rekey_matches(matches, identities)
    rating = elo.elo_rating("p1@m1", "2026-01-08", rekeyed, maps_df)
    assert rating != elo.INITIAL_RATING


def test_teardown_i2_empty_history():
    # After a teardown, identity i2 has empty as-of history at its first
    # match while i1 (the earlier identity on the same page) does not.
    matches = _matches(
        [
            {"match_id": "m1", "date": "2026-01-01", "status": "completed",
             "team1_id": "p", "team1_name": "Alpha", "team2_id": "q",
             "team2_name": "Beta"},
            {"match_id": "m2", "date": "2026-01-08", "status": "completed",
             "team1_id": "p", "team1_name": "Alpha", "team2_id": "q",
             "team2_name": "Beta"},
        ]
    )
    identities = _identities(
        [
            {"match_id": "m1", "side": 1, "team_id": "p",
             "team_name": "Alpha", "team_identity_id": "p@m1"},
            {"match_id": "m1", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
            {"match_id": "m2", "side": 1, "team_id": "p",
             "team_name": "Alpha", "team_identity_id": "p@m2"},
            {"match_id": "m2", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
        ]
    )
    rekeyed = identity_keys.rekey_matches(matches, identities)
    assert asof.matches_as_of("p@m2", "2026-01-08", rekeyed).empty
    assert not asof.matches_as_of("p@m1", "2026-01-08", rekeyed).empty


def _stub_predict_models(monkeypatch, recorded):
    """Stub the Stage-2/Stage-1/M31/enumeration wiring for ``predict``.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        recorded: A list the recording map model appends ``(team_a,
            team_b)`` tuples to.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    def map_model_fn(team_a, team_b, map_name, as_of_date, matches_df, pms_df):
        recorded.append((team_a, team_b))
        return (0.25, 0.25, 0.25, 0.25)

    def step_stub(
        acting_team_id, action, remaining_maps, date, matches_df, maps_df
    ):
        probs = [0.0] * len(remaining_maps)
        probs[0] = 0.6
        if len(remaining_maps) > 1:
            probs[1] = 0.4
        return probs

    def win_rate(team_id, map_name, date, matches_df, maps_df, k):
        return SimpleNamespace(
            wins=5, games=10, prior=0.5, raw_rate=0.5,
            alpha=10.0, beta=10.0, mean=0.5, variance=0.01,
        )

    monkeypatch.setitem(
        predict.evaluate.MODEL_REGISTRY,
        predict._TEMPERATURE_MAP_MODEL_KEY,
        lambda output_dir, version: map_model_fn,
    )
    monkeypatch.setattr(
        predict, "_load_veto_models", lambda output_dir, version: (None, None)
    )
    monkeypatch.setattr(
        predict.conditional_logit_ban,
        "make_veto_step_predictor_fn",
        lambda model: step_stub,
    )
    monkeypatch.setattr(
        predict.conditional_logit_pick,
        "make_veto_step_predictor_fn",
        lambda model: step_stub,
    )
    monkeypatch.setattr(
        predict.map_win_rate, "team_map_win_rate", win_rate
    )
    monkeypatch.setattr(
        predict.veto_marginalized_series,
        "predict_series_outcome_via_veto_marginalization",
        lambda *args, **kwargs: SimpleNamespace(
            probabilities=(0.25, 0.25, 0.25, 0.25),
            best_of=3,
            outcome_order=((2, 0), (2, 1), (1, 2), (0, 2)),
            samples=(),
        ),
    )
    monkeypatch.setattr(
        predict,
        "_veto_sensitivity_from_prediction",
        lambda prediction, ci_level: predict.VetoSensitivity(
            unweighted_band_low=(0.0, 0.0, 0.0, 0.0),
            unweighted_band_high=(0.0, 0.0, 0.0, 0.0),
            band_widths=(0.0, 0.0, 0.0, 0.0),
            mean_band_width=0.0,
            weighted_mean=(0.0, 0.0, 0.0, 0.0),
            weighted_variance=(0.0, 0.0, 0.0, 0.0),
        ),
    )
    monkeypatch.setattr(
        predict.ancestral_veto_sampler,
        "enumerate_veto_sequences",
        lambda *args, **kwargs: [],
    )


def test_predict_maps_page_to_identity_key(tmp_path, monkeypatch):
    # make_predictor's predict closure maps the page id before the
    # stage callables, so a P2 query after the rebrand reaches the map
    # model with the identity's @ key.
    _matches, _identities, pool = _write_rebrand_dataset(tmp_path)
    recorded = []
    _stub_predict_models(monkeypatch, recorded)

    predictor = predict.make_predictor(
        tmp_path, "v1", n_samples=2, bootstrap_models=()
    )
    predictor(
        "p2", "q", "Bo3", pool, "2026-01-08T00:00:00", top_n=2,
        event_name="VCT 2026 EMEA Stage 3",
    )
    assert recorded
    assert all(team_a == "p1@m1" for team_a, _team_b in recorded)
