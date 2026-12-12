"""Tests for utils/season.py (roadmap M44 season/region helpers).

Pure in-memory tests: the season derivation branches, the regex
behaviour, and the left-attach helper's order/length/error contract.
"""

from datetime import datetime

import pandas as pd
import pytest

from utils import season as season_module

# --------------------------------------------------------------------------
# season_from_event_name
# --------------------------------------------------------------------------


def test_season_from_event_name_single_token():
    # Exactly one 20xx token -> that year.
    assert season_module.season_from_event_name(
        "Champions Tour 2024: EMEA Stage 1"
    ) == 2024
    season = season_module.season_from_event_name("VCT 2026: EMEA Stage 2")
    assert season == 2026


def test_season_from_event_name_no_token():
    # No 20xx token -> None.
    assert season_module.season_from_event_name("Test Event") is None
    assert season_module.season_from_event_name("") is None


def test_season_from_event_name_two_distinct_tokens():
    # Two different years -> None (no guess).
    assert season_module.season_from_event_name(
        "Champions Tour 2024-2025 EMEA"
    ) is None


def test_season_from_event_name_same_token_repeated():
    # The same year repeated is one distinct token -> that year.
    season = season_module.season_from_event_name("2024 EMEA 2024 Finals")
    assert season == 2024


def test_season_from_event_name_non_string():
    # A non-string event name -> None (not a raise).
    assert season_module.season_from_event_name(None) is None
    assert season_module.season_from_event_name(1234) is None


def test_season_from_event_name_token_not_part_of_longer_number():
    # A 20xx inside a longer digit run is not a standalone year token.
    assert season_module.season_from_event_name("Match 12024") is None


# --------------------------------------------------------------------------
# derive_season
# --------------------------------------------------------------------------


def test_derive_season_event_name_branch():
    # Token present -> (token year, "event_name"), even if a date is also
    # present.
    assert season_module.derive_season(
        "VCT 2025: EMEA Stage 1", datetime(2025, 3, 26)
    ) == (2025, "event_name")


def test_derive_season_date_branch():
    # No token -> (date.year, "date").
    assert season_module.derive_season(
        "Test Event", datetime(2024, 5, 1)
    ) == (2024, "date")


def test_derive_season_missing_branch():
    # No token and no date -> (None, "missing").
    assert season_module.derive_season("Test Event", None) == (None, "missing")


def test_derive_season_disagreement_token_wins():
    # When a token and a date disagree the token wins (the caller logs
    # and counts the mismatch separately).
    season, source = season_module.derive_season(
        "VCT 2024: EMEA Stage 1", datetime(2025, 1, 1)
    )
    assert season == 2024
    assert source == "event_name"


# --------------------------------------------------------------------------
# attach_season_region
# --------------------------------------------------------------------------


def _matches_df(rows):
    """Build a matches table with the season/region columns.

    Args:
        rows: A list of ``(match_id, season, region)`` tuples.

    Returns:
        A ``pandas.DataFrame`` with columns ``match_id, season, region``.

    Raises:
        Nothing.
    """
    return pd.DataFrame(rows, columns=["match_id", "season", "region"])


def test_attach_season_region_keeps_order_and_length():
    # The result has the input's exact row order and length, with the
    # two trailing columns attached per match_id.
    df = pd.DataFrame(
        [
            {"match_id": "m2", "x": 1},
            {"match_id": "m1", "x": 2},
            {"match_id": "m2", "x": 3},
        ],
        columns=["match_id", "x"],
    )
    matches = _matches_df(
        [("m1", 2024, "emea"), ("m2", 2025, "emea")]
    ).astype({"season": "Int64"})
    out = season_module.attach_season_region(df, matches)
    assert list(out.columns) == ["match_id", "x", "season", "region"]
    assert list(out["match_id"]) == ["m2", "m1", "m2"]
    assert list(out["season"]) == [2025, 2024, 2025]
    assert list(out["region"]) == ["emea", "emea", "emea"]


def test_attach_season_region_unknown_id_is_null():
    # A row whose match_id is absent from matches gets null season and
    # null region (not an error).
    df = pd.DataFrame(
        [{"match_id": "m1", "x": 1}, {"match_id": "m9", "x": 2}],
        columns=["match_id", "x"],
    )
    matches = _matches_df([("m1", 2024, "emea")]).astype({"season": "Int64"})
    out = season_module.attach_season_region(df, matches)
    assert list(out["season"]) == [2024, pd.NA]
    assert pd.isna(out["region"].iloc[1])


def test_attach_season_region_missing_columns_raises_keyerror():
    # A stale matches table without season/region raises KeyError whose
    # message tells the caller to re-run materialize.
    df = pd.DataFrame([{"match_id": "m1", "x": 1}], columns=["match_id", "x"])
    matches = pd.DataFrame([{"match_id": "m1"}], columns=["match_id"])
    with pytest.raises(KeyError, match="re-run"):
        season_module.attach_season_region(df, matches)


def test_attach_season_region_duplicate_ids_raise_valueerror():
    # Duplicate match_ids in matches would fan the merge out, so it is
    # refused loudly.
    df = pd.DataFrame([{"match_id": "m1", "x": 1}], columns=["match_id", "x"])
    matches = _matches_df(
        [("m1", 2024, "emea"), ("m1", 2025, "emea")]
    ).astype({"season": "Int64"})
    with pytest.raises(ValueError, match="duplicate"):
        season_module.attach_season_region(df, matches)


def test_attach_season_region_missing_id_col_in_df_raises():
    # The input table must carry the join key.
    df = pd.DataFrame([{"x": 1}], columns=["x"])
    matches = _matches_df([("m1", 2024, "emea")]).astype({"season": "Int64"})
    with pytest.raises(KeyError, match="match_id"):
        season_module.attach_season_region(df, matches)
