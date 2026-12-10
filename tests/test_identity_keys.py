"""Tests for ``drivers.identity_keys`` (M43d2) and the feature loader.

All synthetic: small matches/identity/maps frames built inline, then the
pure helpers or the loader are exercised.
"""

import pandas as pd
import pytest

from drivers import evaluate, identity_keys
from tests._shared import write_identity_table_1to1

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
             "team_name": "Alpha", "team_identity_id": "i1"},
            {"match_id": "m1", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
            {"match_id": "m2", "side": 1, "team_id": "p",
             "team_name": "Alpha", "team_identity_id": "i2"},
            {"match_id": "m2", "side": 2, "team_id": "q",
             "team_name": "Beta", "team_identity_id": "q@m1"},
        ]
    )
    rekeyed = identity_keys.rekey_matches(matches, identities)
    assert list(rekeyed["team1_id"]) == ["i1", "i2"]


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
