"""Tests for materialize (roadmap M8): v1 dataset materialisation.

Follows the tests/test_scrape.py pattern of testing a root-level
module: small in-memory Match/MapResult/VetoAction/PlayerStats fixtures
built directly (not from real HTML), a temp SQLite cache via
--db-path, and a temp output dir via --output-dir/--version. No live
network, no real cache/data directories.
"""

import json
import logging
from datetime import date, datetime

import pandas as pd
import pytest

from drivers import materialize
from scraper import cache
from scraper.models import MapResult, Match, PlayerStats, Team, VetoAction
from utils.config import Config, Era

# Sentinel distinguishing "caller did not pass date" (use the fixed
# fixture date) from "caller explicitly wants date=None" (a dateless
# match) — the dateless-match test needs to force None while every
# other caller wants the fixed date without spelling it out.
_UNSET = object()
# Match.date is documented as naive UTC (scraper.models), so the
# fixture mirrors that rather than attaching a tzinfo (the same reason
# test_cache.py's make_match fixture builds a naive datetime).
_FIXED_DATE = datetime(2026, 7, 15, 11, 0, 0)


def _make_match(
    match_id="1",
    status="completed",
    date=_UNSET,
    scores=None,
    unfinished=False,
    veto=False,
    player_stats=False,
    event_name="Test Event",
):
    """Build a small Match fixture for materialisation tests.

    Args:
        match_id: The match id to use (also becomes the URL suffix).
        status: The match's ``status`` field ("completed", "live" or
            "upcoming").
        date: The match's naive-UTC ``date``. The default (the
            module-level ``_UNSET`` sentinel) means "use the fixed
            2026-07-15 11:00 date"; pass ``None`` explicitly to build
            a dateless match.
        scores: List of ``(team1_score, team2_score)`` tuples; one
            finished :class:`MapResult` is built per tuple (winner
            derived from the higher score).
        unfinished: When ``True``, append a fully-absent map (all
            scores and winner ``None``) after the finished maps — the
            only "unfinished" MapResult that can be constructed without
            raising (a partially-filled one fails
            ``MapResult.__post_init__`` itself).
        veto: When ``True``, attach a two-action veto sequence (a ban
            and a decider) to the match.
        player_stats: When ``True``, attach two :class:`PlayerStats`
            rows to every map in ``maps`` (including the unfinished
            one, so tests can assert unfinished-map stats are dropped).
        event_name: The match's ``event_name`` field (default
            ``"Test Event"``, which carries no year token, so season
            falls back to the date's year).

    Returns:
        The constructed :class:`Match`.

    Raises:
        Nothing.
    """
    maps = []
    for s1, s2 in scores or []:
        winner = "Alpha" if s1 > s2 else "Beta"
        maps.append(
            MapResult(
                map_name=f"Map{len(maps)}",
                team1_score=s1,
                team2_score=s2,
                winner=winner,
            )
        )
    if unfinished:
        maps.append(
            MapResult(
                map_name="Unfinished",
                team1_score=None,
                team2_score=None,
                winner=None,
            )
        )
    if player_stats:
        for m in maps:
            m.player_stats = [
                PlayerStats(
                    player_name="player-a",
                    team_name="Alpha",
                    rating=1.2,
                    kills=20,
                    deaths=10,
                    assists=5,
                    agents=["Jett"],
                ),
                PlayerStats(
                    player_name="player-b",
                    team_name="Beta",
                    rating=0.9,
                    kills=12,
                    deaths=18,
                    assists=7,
                    agents=["Omen", "Kayo"],
                ),
            ]
    veto_actions = []
    if veto:
        veto_actions = [
            VetoAction(step_index=0, team="Alpha", action="ban", map_name="Split"),
            VetoAction(step_index=4, team=None, action="decider", map_name="Haven"),
        ]
    return Match(
        match_id=match_id,
        url=f"https://www.vlr.gg/{match_id}/alpha-vs-beta",
        event_name=event_name,
        date=_FIXED_DATE if date is _UNSET else date,
        team1=Team(name="Alpha", team_id="1"),
        team2=Team(name="Beta", team_id="2"),
        team1_score=2 if scores else None,
        team2_score=0 if scores else None,
        best_of="Bo3",
        maps=maps,
        veto_actions=veto_actions,
        status=status,
    )


def _seed_illegal_row(db, match_id="2"):
    """Insert a raw cache row whose data fails score validity.

    Mirrors the seeding technique in tests/test_cache.py: a finished
    map at 13-12 with a declared winner is an illegal OT scoreline
    (winning margin below 2), so ``MapResult.__post_init__`` raises
    :class:`IllegalScoreError` when the row is deserialized. This is
    the "genuine data problem" kind of bad row, distinct from a
    corrupt row (bad JSON), and :func:`materialize.load_completed_matches`
    must skip and count it rather than aborting the whole run.

    Args:
        db: Path to the temp cache database.
        match_id: The id to store the illegal row under.

    Returns:
        Nothing; the row is committed to ``db``.

    Raises:
        Nothing (SQLite errors would propagate).
    """
    conn = cache.get_connection(db)
    try:
        conn.execute(
            "INSERT INTO matches (match_id, url, data, cached_at) VALUES (?, ?, ?, ?)",
            (
                match_id,
                "https://x",
                json.dumps(
                    {
                        "match_id": match_id,
                        "url": "https://x",
                        "event_name": "Test Event",
                        "date": None,
                        "team1": {"name": "Alpha", "team_id": "1"},
                        "team2": {"name": "Beta", "team_id": "2"},
                        "team1_score": 1,
                        "team2_score": 0,
                        "best_of": "Bo3",
                        "maps": [
                            {
                                "map_name": "Ascent",
                                "team1_score": 13,
                                "team2_score": 12,
                                "winner": "Alpha",
                                "duration": "41:10",
                            }
                        ],
                        "status": "completed",
                    }
                ),
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------
# parse_args
# --------------------------------------------------------------------------


def test_parse_args_defaults():
    # Defaults: version v1, output dir "data", db path None (meaning
    # scraper.cache's own default).
    args = materialize.parse_args([])
    assert args.version == "v1"
    assert args.output_dir == "data"
    assert args.db_path is None


def test_parse_args_overrides():
    # Each flag overrides its default and is passed through verbatim.
    args = materialize.parse_args(
        ["--version", "v2", "--output-dir", "/tmp/out", "--db-path", "/tmp/c.sqlite3"]
    )
    assert args.version == "v2"
    assert args.output_dir == "/tmp/out"
    assert args.db_path == "/tmp/c.sqlite3"


# --------------------------------------------------------------------------
# load_completed_matches
# --------------------------------------------------------------------------


def test_load_completed_matches_filters_statuses(tmp_path):
    # Only completed matches survive; live/upcoming matches are counted
    # and skipped, not materialised (they carry partial or absent
    # scores and are not training rows).
    db = tmp_path / "c.sqlite3"
    cache.set_cached_match(_make_match("1", status="completed"), db_path=db)
    cache.set_cached_match(_make_match("2", status="live"), db_path=db)
    cache.set_cached_match(_make_match("3", status="upcoming"), db_path=db)
    matches, counts = materialize.load_completed_matches(db_path=db)
    assert [m.match_id for m in matches] == ["1"]
    assert counts == {
        "total_cached": 3,
        "matches_skipped_invalid": 0,
        "matches_skipped_not_completed": 2,
    }


def test_load_completed_matches_skips_illegal_row(tmp_path):
    # A cached row that deserializes to an illegal scoreline raises
    # IllegalScoreError out of get_cached_match; the loader must catch
    # it, count it as skipped-invalid, and keep loading the rest rather
    # than aborting the whole materialisation.
    db = tmp_path / "c.sqlite3"
    cache.set_cached_match(_make_match("1", status="completed"), db_path=db)
    _seed_illegal_row(db, match_id="2")
    matches, counts = materialize.load_completed_matches(db_path=db)
    assert [m.match_id for m in matches] == ["1"]
    assert counts == {
        "total_cached": 2,
        "matches_skipped_invalid": 1,
        "matches_skipped_not_completed": 0,
    }


def test_load_completed_matches_skips_corrupt_row(tmp_path):
    # A corrupt row (unparseable JSON) returns None from
    # get_cached_match; the loader counts it as skipped-invalid rather
    # than treating it as a completed match.
    db = tmp_path / "c.sqlite3"
    cache.set_cached_match(_make_match("1", status="completed"), db_path=db)
    conn = cache.get_connection(db)
    try:
        conn.execute(
            "INSERT INTO matches (match_id, url, data, cached_at) VALUES (?, ?, ?, ?)",
            ("2", "https://x", "{not json", "2026-01-01T00:00:00+00:00"),
        )
        conn.commit()
    finally:
        conn.close()
    matches, counts = materialize.load_completed_matches(db_path=db)
    assert [m.match_id for m in matches] == ["1"]
    assert counts == {
        "total_cached": 2,
        "matches_skipped_invalid": 1,
        "matches_skipped_not_completed": 0,
    }


def test_load_completed_matches_empty_cache(tmp_path):
    # An empty cache yields no matches and zero skips, not an error.
    db = tmp_path / "c.sqlite3"
    matches, counts = materialize.load_completed_matches(db_path=db)
    assert matches == []
    assert counts == {
        "total_cached": 0,
        "matches_skipped_invalid": 0,
        "matches_skipped_not_completed": 0,
    }


# --------------------------------------------------------------------------
# build_matches_table
# --------------------------------------------------------------------------


def test_build_matches_table_columns_and_values():
    # One row per match, fixed column order, team objects flattened to
    # scalar columns, date rendered as an ISO string, and the trailing
    # season/region columns populated (season from the date fallback,
    # region null when no region argument is passed).
    df, counts = materialize.build_matches_table(
        [_make_match("1", scores=[(13, 11)])]
    )
    assert list(df.columns) == list(materialize.MATCHES_COLUMNS)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["match_id"] == "1"
    assert row["url"] == "https://www.vlr.gg/1/alpha-vs-beta"
    assert row["event_name"] == "Test Event"
    assert row["date"] == "2026-07-15T11:00:00"
    assert row["team1_name"] == "Alpha"
    assert row["team1_id"] == "1"
    assert row["team2_name"] == "Beta"
    assert row["team1_score"] == 2
    assert row["best_of"] == "Bo3"
    assert row["status"] == "completed"
    assert row["season"] == 2026
    assert pd.isna(row["region"])
    assert str(df["season"].dtype) == "Int64"
    assert counts == {
        "event_name": 0,
        "date": 1,
        "missing": 0,
        "mismatch": 0,
    }


# series_stage is the last matches column, with a stage or None.
def test_build_matches_table_series_stage():
    m1 = _make_match("1", scores=[(13, 11)])
    m1.series_stage = "Playoffs: Grand Final"
    m2 = _make_match("2", scores=[(13, 11)])
    df, _ = materialize.build_matches_table(
        [m1, m2], region="emea"
    )
    assert list(df.columns)[-1] == "series_stage"
    by_id = df.set_index("match_id")
    assert by_id.loc["1", "series_stage"] == "Playoffs: Grand Final"
    assert pd.isna(by_id.loc["2", "series_stage"])


def test_build_matches_table_region_argument():
    # The region argument is written on every row; omitting it writes a
    # null region column.
    df, _ = materialize.build_matches_table(
        [_make_match("1", scores=[(13, 11)])], region="emea"
    )
    assert df.iloc[0]["region"] == "emea"


def test_build_matches_table_dateless_match():
    # A match with date=None materializes its date column as NaN, not
    # a fabricated timestamp, and its season is null (missing source).
    df, counts = materialize.build_matches_table([_make_match("1", date=None)])
    assert len(df) == 1
    assert pd.isna(df.iloc[0]["date"])
    assert pd.isna(df.iloc[0]["season"])
    assert str(df["season"].dtype) == "Int64"
    assert counts == {
        "event_name": 0,
        "date": 0,
        "missing": 1,
        "mismatch": 0,
    }


def test_build_matches_table_season_from_event_name_and_mismatch(caplog):
    # An event-name year token wins over the date; a token that
    # disagrees with the date's year is logged and counted as a
    # mismatch, still keeping the token.
    import logging

    with caplog.at_level(logging.WARNING):
        df, counts = materialize.build_matches_table(
            [
                _make_match(
                    "1",
                    event_name="VCT 2024: EMEA Stage 1",
                    date=datetime(2024, 5, 1),
                ),
                _make_match(
                    "2",
                    event_name="VCT 2024: EMEA Stage 1",
                    date=datetime(2025, 5, 1),
                ),
            ]
        )
    assert list(df["season"]) == [2024, 2024]
    assert counts == {
        "event_name": 2,
        "date": 0,
        "missing": 0,
        "mismatch": 1,
    }
    assert "disagrees" in caplog.text


# --------------------------------------------------------------------------
# build_maps_table
# --------------------------------------------------------------------------


def test_build_maps_table_map_index_and_skip():
    # One row per finished map; map_index is the 0-based position in
    # match.maps; a fully-absent map (winner None) is excluded and
    # counted in the returned skip integer.
    match = _make_match("1", scores=[(13, 11), (16, 14)], unfinished=True)
    df, skipped = materialize.build_maps_table([match])
    assert skipped == 1
    assert len(df) == 2
    assert list(df.columns) == list(materialize.MAPS_COLUMNS)
    assert list(df["match_id"]) == ["1", "1"]
    assert list(df["map_index"]) == [0, 1]
    assert list(df["map_name"]) == ["Map0", "Map1"]
    # (13, 11) -> Alpha wins; (16, 14) -> Alpha wins (16 > 14).
    assert list(df["winner"]) == ["Alpha", "Alpha"]


def test_build_maps_table_half_split_columns_carried_through():
    # The eight half-split columns are present; a finished map with no
    # parsed half data legitimately has NaN there.
    df, skipped = materialize.build_maps_table([_make_match("1", scores=[(13, 6)])])
    assert skipped == 0
    assert len(df) == 1
    assert pd.isna(df.iloc[0]["team1_first_half_rounds"])
    assert pd.isna(df.iloc[0]["team2_def_rounds"])


def test_is_finished_map_predicate():
    # The shared finished-map predicate (review finding: build_maps_table
    # used to inline ``winner is None`` instead of sharing the
    # definition with build_player_map_stats_table). winner set ->
    # finished; winner None -> not finished, so both tables funnel
    # through one definition that cannot drift.
    finished = MapResult(
        map_name="Ascent", team1_score=13, team2_score=11, winner="Alpha"
    )
    unfinished = MapResult(
        map_name="Ascent", team1_score=None, team2_score=None, winner=None
    )
    assert materialize._is_finished_map(finished) is True
    assert materialize._is_finished_map(unfinished) is False


# --------------------------------------------------------------------------
# build_veto_actions_table
# --------------------------------------------------------------------------


def test_build_veto_actions_table_rows_and_values():
    # One row per veto action, only for matches that have one; a match
    # with no veto note contributes zero rows.
    m1 = _make_match("1", veto=True)
    m2 = _make_match("2")
    df = materialize.build_veto_actions_table([m1, m2])
    assert list(df.columns) == list(materialize.VETO_ACTIONS_COLUMNS)
    assert len(df) == 2
    assert list(df["match_id"]) == ["1", "1"]
    assert list(df["step_index"]) == [0, 4]
    assert list(df["action"]) == ["ban", "decider"]
    # Decider actions have no acting team.
    assert pd.isna(df.iloc[1]["team"])


# --------------------------------------------------------------------------
# build_player_map_stats_table
# --------------------------------------------------------------------------


def test_build_player_map_stats_join_and_agents_json():
    # One row per player per finished map; (match_id, map_index) aligns
    # with the maps table; agents round-trips through agents_json.
    match = _make_match("1", scores=[(13, 11), (16, 14)], player_stats=True)
    df = materialize.build_player_map_stats_table([match])
    assert list(df.columns) == list(materialize.PLAYER_MAP_STATS_COLUMNS)
    assert len(df) == 4  # 2 players x 2 finished maps
    assert list(df["match_id"]) == ["1", "1", "1", "1"]
    assert list(df["map_index"]) == [0, 0, 1, 1]
    assert json.loads(df.iloc[0]["agents_json"]) == ["Jett"]
    assert json.loads(df.iloc[1]["agents_json"]) == ["Omen", "Kayo"]
    assert df.iloc[0]["kills"] == 20


def test_build_player_map_stats_drops_unfinished_map_stats():
    # Stats attached to an unfinished map are dropped alongside that
    # map (the maps table has no row for it, so the FK cannot dangle):
    # player rows exist only for finished maps.
    match = _make_match(
        "1", scores=[(13, 11)], unfinished=True, player_stats=True
    )
    df = materialize.build_player_map_stats_table([match])
    assert len(df) == 2  # only the finished map's two players
    assert set(df["map_index"]) == {0}


def test_player_id_column_order_and_values():
    # M43a: player_id sits immediately after player_name, and its
    # values flow from PlayerStats (str or None).
    columns = materialize.PLAYER_MAP_STATS_COLUMNS
    assert columns.index("player_id") == columns.index("player_name") + 1
    match = _make_match("1", scores=[(13, 11)], player_stats=True)
    match.maps[0].player_stats[0].player_id = "8369"
    match.maps[0].player_stats[1].player_id = None
    df = materialize.build_player_map_stats_table([match])
    assert df.iloc[0]["player_id"] == "8369"
    assert pd.isna(df.iloc[1]["player_id"])


def test_sanity_report_player_rows_missing_id():
    # M43a: player_rows_missing_id counts rows whose player_id is None.
    match = _make_match("1", scores=[(13, 11)], player_stats=True)
    match.maps[0].player_stats[0].player_id = "8369"
    match.maps[0].player_stats[1].player_id = None
    df = materialize.build_player_map_stats_table([match])
    report = materialize.build_sanity_report(
        {
            "matches": pd.DataFrame(
                [{"best_of": "Bo3", "season": 2026}],
                columns=["best_of", "season"],
            ),
            "maps": pd.DataFrame(
                [{"team1_score": 13, "team2_score": 11}],
                columns=["team1_score", "team2_score"],
            ),
            "veto_actions": pd.DataFrame(
                columns=materialize.VETO_ACTIONS_COLUMNS
            ),
            "player_map_stats": df,
        },
        {
            "total_cached": 1,
            "matches_skipped_invalid": 0,
            "matches_skipped_not_completed": 0,
        },
        maps_skipped_incomplete=0,
    )
    assert report["player_rows_missing_id"] == 1


def test_build_player_map_stats_empty_table_has_player_id_column():
    # An empty run yields a 0-row table that still has the player_id
    # column (and it is part of the canonical column tuple).
    df = materialize.build_player_map_stats_table([])
    assert len(df) == 0
    assert "player_id" in df.columns


# --------------------------------------------------------------------------
# build_sanity_report
# --------------------------------------------------------------------------


def test_build_sanity_report_ot_rate_and_format_mix():
    # ot_rate is the fraction of finished maps whose winning score
    # exceeds 13 (16-14 is OT; 13-11 and 13-6 are regulation);
    # format_mix counts best_of values with an "unknown" bucket for
    # None.
    tables = {
        "matches": pd.DataFrame(
            [
                {"best_of": "Bo3", "season": 2024},
                {"best_of": "Bo5", "season": 2025},
                {"best_of": None, "season": None},
            ],
            columns=["best_of", "season"],
        ),
        "maps": pd.DataFrame(
            [
                {"team1_score": 13, "team2_score": 11},
                {"team1_score": 16, "team2_score": 14},
                {"team1_score": 13, "team2_score": 6},
            ],
            columns=["team1_score", "team2_score"],
        ),
        "veto_actions": pd.DataFrame(columns=materialize.VETO_ACTIONS_COLUMNS),
        "player_map_stats": pd.DataFrame(
            columns=materialize.PLAYER_MAP_STATS_COLUMNS
        ),
    }
    report = materialize.build_sanity_report(
        tables,
        {
            "total_cached": 4,
            "matches_skipped_invalid": 1,
            "matches_skipped_not_completed": 0,
        },
        maps_skipped_incomplete=2,
    )
    assert report["row_counts"] == {
        "matches": 3,
        "maps": 3,
        "veto_actions": 0,
        "player_map_stats": 0,
    }
    assert report["map_count"] == 3
    assert report["ot_rate"] == pytest.approx(1 / 3)
    assert report["format_mix"] == {"Bo3": 1, "Bo5": 1, "unknown": 1}
    assert report["total_cached"] == 4
    assert report["matches_skipped_invalid"] == 1
    assert report["matches_skipped_not_completed"] == 0
    assert report["maps_skipped_incomplete"] == 2
    # Season distribution over the matches table (sorted keys, "null"
    # only because one match has a null season), and the default
    # (all-zero) source/mismatch counts when season_derivation is not
    # passed.
    assert report["season_counts"] == {"2024": 1, "2025": 1, "null": 1}
    assert report["season_source_counts"] == {
        "event_name": 0,
        "date": 0,
        "missing": 0,
    }
    assert report["season_date_year_mismatch"] == 0


def test_build_sanity_report_season_derivation_passthrough():
    # The season_derivation dict from build_matches_table flows into the
    # three report keys without re-derivation.
    tables = {
        "matches": pd.DataFrame(
            [{"best_of": "Bo3", "season": 2026}],
            columns=["best_of", "season"],
        ),
        "maps": pd.DataFrame(columns=["team1_score", "team2_score"]),
        "veto_actions": pd.DataFrame(columns=materialize.VETO_ACTIONS_COLUMNS),
        "player_map_stats": pd.DataFrame(
            columns=materialize.PLAYER_MAP_STATS_COLUMNS
        ),
    }
    report = materialize.build_sanity_report(
        tables,
        {
            "total_cached": 1,
            "matches_skipped_invalid": 0,
            "matches_skipped_not_completed": 0,
        },
        maps_skipped_incomplete=0,
        season_derivation={
            "event_name": 1,
            "date": 0,
            "missing": 0,
            "mismatch": 0,
        },
    )
    assert report["season_counts"] == {"2026": 1}
    assert report["season_source_counts"] == {
        "event_name": 1,
        "date": 0,
        "missing": 0,
    }
    assert report["season_date_year_mismatch"] == 0


def test_build_sanity_report_zero_maps_ot_rate_none():
    # With no finished maps the OT rate is None (not a
    # ZeroDivisionError), the format mix is empty, and row counts are
    # all zero.
    tables = {
        "matches": pd.DataFrame(columns=["best_of", "season"]),
        "maps": pd.DataFrame(columns=["team1_score", "team2_score"]),
        "veto_actions": pd.DataFrame(columns=materialize.VETO_ACTIONS_COLUMNS),
        "player_map_stats": pd.DataFrame(
            columns=materialize.PLAYER_MAP_STATS_COLUMNS
        ),
    }
    report = materialize.build_sanity_report(
        tables,
        {
            "total_cached": 0,
            "matches_skipped_invalid": 0,
            "matches_skipped_not_completed": 0,
        },
        maps_skipped_incomplete=0,
    )
    assert report["map_count"] == 0
    assert report["ot_rate"] is None
    assert report["format_mix"] == {}
    assert report["row_counts"]["matches"] == 0


def test_build_sanity_report_null_score_map_excluded_from_ot_rate(caplog):
    # A finished map with a winner but a null score (which bypasses
    # MapResult.__post_init__'s validation) must be warned about and
    # excluded from the OT denominator, not silently deflate ot_rate
    # while still counting toward map_count.
    tables = {
        "matches": pd.DataFrame(
            [{"best_of": "Bo3", "season": 2026}],
            columns=["best_of", "season"],
        ),
        "maps": pd.DataFrame(
            [
                {"team1_score": 16, "team2_score": 14},
                {"team1_score": None, "team2_score": 11},
            ],
            columns=["team1_score", "team2_score"],
        ),
        "veto_actions": pd.DataFrame(columns=materialize.VETO_ACTIONS_COLUMNS),
        "player_map_stats": pd.DataFrame(
            columns=materialize.PLAYER_MAP_STATS_COLUMNS
        ),
    }
    with caplog.at_level(logging.WARNING):
        report = materialize.build_sanity_report(
            tables,
            {
                "total_cached": 1,
                "matches_skipped_invalid": 0,
                "matches_skipped_not_completed": 0,
            },
            maps_skipped_incomplete=0,
        )
    assert report["map_count"] == 2
    assert report["maps_skipped_null_score"] == 1
    # Only the (16, 14) map is classifiable; it is OT, so 1/1.
    assert report["ot_rate"] == pytest.approx(1.0)
    assert "null" in caplog.text


# --------------------------------------------------------------------------
# main — end to end
# --------------------------------------------------------------------------


def test_main_end_to_end(tmp_path, caplog):
    # Seeding two completed matches (with maps, veto actions and player
    # stats) plus one live match, materialising to a temp output dir:
    # the four parquet files and report.json appear under
    # output_dir/version/, row counts round-trip, the report's counts
    # are internally consistent, the live match is absent from every
    # table, and main returns 0.
    caplog.set_level(logging.INFO)
    db = tmp_path / "cache.sqlite3"
    outdir = tmp_path / "out"
    cache.set_cached_match(
        _make_match("1", scores=[(13, 11)], veto=True, player_stats=True),
        db_path=db,
    )
    cache.set_cached_match(
        _make_match("2", scores=[(13, 6), (16, 14)], player_stats=True),
        db_path=db,
    )
    cache.set_cached_match(_make_match("3", status="live"), db_path=db)

    rc = materialize.main(
        ["--db-path", str(db), "--output-dir", str(outdir), "--version", "v1"]
    )
    assert rc == 0

    version_dir = outdir / "v1"
    for name in ("matches", "maps", "veto_actions", "player_map_stats"):
        assert (version_dir / f"{name}.parquet").exists()
    assert (version_dir / "report.json").exists()

    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    maps_df = pd.read_parquet(version_dir / "maps.parquet")
    veto_df = pd.read_parquet(version_dir / "veto_actions.parquet")
    player_df = pd.read_parquet(version_dir / "player_map_stats.parquet")

    assert len(matches_df) == 2
    assert set(matches_df["match_id"]) == {"1", "2"}
    assert len(maps_df) == 3  # 1 finished map + 2 finished maps
    assert set(maps_df["match_id"]) == {"1", "2"}
    assert len(veto_df) == 2  # match 1's two veto actions
    assert len(player_df) == 6  # 2 players x (1 + 2) finished maps

    report = json.loads((version_dir / "report.json").read_text())
    assert report["row_counts"] == {
        "matches": 2,
        "maps": 3,
        "veto_actions": 2,
        "player_map_stats": 6,
    }
    # One of the three maps is OT (16-14).
    assert report["ot_rate"] == pytest.approx(1 / 3)
    assert report["format_mix"] == {"Bo3": 2}
    assert report["total_cached"] == 3
    assert report["matches_skipped_not_completed"] == 1
    # M44: season falls back to the date's year (no token in "Test
    # Event"), region is the real config's "emea", and the report
    # carries the season distribution/source keys.
    assert list(matches_df["season"]) == [2026, 2026]
    assert list(matches_df["region"]) == ["emea", "emea"]
    assert report["season_counts"] == {"2026": 2}
    assert report["season_source_counts"] == {
        "event_name": 0,
        "date": 2,
        "missing": 0,
    }
    assert report["season_date_year_mismatch"] == 0
    assert "wrote" in caplog.text


def test_main_writes_region_from_config_seam(tmp_path):
    # region flows from the config seam (config.region), not from a
    # hardcoded literal in the driver.
    db = tmp_path / "cache.sqlite3"
    outdir = tmp_path / "out"
    cache.set_cached_match(_make_match("1", scores=[(13, 11)]), db_path=db)
    rc = materialize.main(
        ["--db-path", str(db), "--output-dir", str(outdir), "--version", "v1"],
        config=_scope_config(None),
    )
    assert rc == 0
    matches_df = pd.read_parquet(outdir / "v1" / "matches.parquet")
    assert list(matches_df["region"]) == ["emea"]
    assert list(matches_df["season"]) == [2026]


def test_main_zero_completed_matches_returns_1(tmp_path):
    # With only a live match cached, the run still completes
    # mechanically — schema-correct empty parquet files and a report
    # are written — but returns 1 so an empty v1 dataset never looks
    # like a healthy run in an automation exit code.
    db = tmp_path / "cache.sqlite3"
    outdir = tmp_path / "out"
    cache.set_cached_match(_make_match("3", status="live"), db_path=db)

    rc = materialize.main(
        ["--db-path", str(db), "--output-dir", str(outdir), "--version", "v1"]
    )
    assert rc == 1

    version_dir = outdir / "v1"
    expected_columns = {
        "matches": materialize.MATCHES_COLUMNS,
        "maps": materialize.MAPS_COLUMNS,
        "veto_actions": materialize.VETO_ACTIONS_COLUMNS,
        "player_map_stats": materialize.PLAYER_MAP_STATS_COLUMNS,
    }
    for name, columns in expected_columns.items():
        df = pd.read_parquet(version_dir / f"{name}.parquet")
        assert len(df) == 0
        assert list(df.columns) == list(columns)
    # The empty matches table keeps season as nullable Int64 (not float
    # or object), so empty and non-empty runs write the same schema.
    matches_empty = pd.read_parquet(version_dir / "matches.parquet")
    assert str(matches_empty["season"].dtype) == "Int64"
    report = json.loads((version_dir / "report.json").read_text())
    assert report["row_counts"]["matches"] == 0
    assert report["ot_rate"] is None


# --------------------------------------------------------------------------
# dataset_scopes (M43c D3) — version floor
# --------------------------------------------------------------------------


def _scope_config(scope_from):
    """Build a Config with an optional v1 scope floor.

    Args:
        scope_from: The inclusive ``date`` floor for ``v1``, or
            ``None`` for a config with no scope entry.

    Returns:
        A :class:`utils.config.Config` whose ``dataset_scopes`` has
        ``{"v1": scope_from}`` when ``scope_from`` is not ``None``,
        and is empty otherwise.

    Raises:
        Nothing.
    """
    eras = (
        Era(
            name="2026-abyss",
            start=date(2026, 8, 17),
            end=None,
            map_pool=("Abyss", "Ascent"),
        ),
    )
    scopes = {} if scope_from is None else {"v1": scope_from}
    return Config(
        region="emea",
        eras=eras,
        active_era=eras[0],
        event_urls=(
            (
                "https://www.vlr.gg/event/matches/2976/"
                "vct-2026-emea-stage-2/?group=completed"
            ),
        ),
        dataset_scopes=scopes,
    )


def test_main_scope_floor_filters_older_matches(tmp_path):
    # A cache holding a 2024 match and a 2026 match, materialised to v1
    # with a 2026-04-01 floor: only the 2026 match appears in all four
    # tables, and the report counts 1 skipped out of scope.
    db = tmp_path / "cache.sqlite3"
    outdir = tmp_path / "out"
    cache.set_cached_match(
        _make_match(
            "old", date=datetime(2024, 5, 1), scores=[(13, 11)],
            veto=True, player_stats=True,
        ),
        db_path=db,
    )
    cache.set_cached_match(
        _make_match(
            "new", date=datetime(2026, 7, 15), scores=[(13, 11)],
            veto=True, player_stats=True,
        ),
        db_path=db,
    )
    rc = materialize.main(
        ["--db-path", str(db), "--output-dir", str(outdir), "--version", "v1"],
        config=_scope_config(date(2026, 4, 1)),
    )
    assert rc == 0

    version_dir = outdir / "v1"
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    maps_df = pd.read_parquet(version_dir / "maps.parquet")
    veto_df = pd.read_parquet(version_dir / "veto_actions.parquet")
    player_df = pd.read_parquet(version_dir / "player_map_stats.parquet")
    assert set(matches_df["match_id"]) == {"new"}
    assert set(maps_df["match_id"]) == {"new"}
    assert set(veto_df["match_id"]) == {"new"}
    assert set(player_df["match_id"]) == {"new"}

    report = json.loads((version_dir / "report.json").read_text())
    assert report["matches_skipped_out_of_scope"] == 1


def test_main_no_scope_entry_keeps_everything(tmp_path):
    # A version with no dataset_scopes entry keeps both matches (the
    # pre-M43c behaviour) and reports 0 skipped out of scope.
    db = tmp_path / "cache.sqlite3"
    outdir = tmp_path / "out"
    cache.set_cached_match(
        _make_match("old", date=datetime(2024, 5, 1), scores=[(13, 11)]),
        db_path=db,
    )
    cache.set_cached_match(
        _make_match("new", date=datetime(2026, 7, 15), scores=[(13, 11)]),
        db_path=db,
    )
    rc = materialize.main(
        ["--db-path", str(db), "--output-dir", str(outdir), "--version", "v1"],
        config=_scope_config(None),
    )
    assert rc == 0
    matches_df = pd.read_parquet(outdir / "v1" / "matches.parquet")
    assert set(matches_df["match_id"]) == {"old", "new"}
    report = json.loads((outdir / "v1" / "report.json").read_text())
    assert report["matches_skipped_out_of_scope"] == 0


def test_main_scope_floor_is_inclusive(tmp_path):
    # A match dated exactly on the floor is kept, not dropped.
    db = tmp_path / "cache.sqlite3"
    outdir = tmp_path / "out"
    cache.set_cached_match(
        _make_match("edge", date=datetime(2026, 4, 1), scores=[(13, 11)]),
        db_path=db,
    )
    rc = materialize.main(
        ["--db-path", str(db), "--output-dir", str(outdir), "--version", "v1"],
        config=_scope_config(date(2026, 4, 1)),
    )
    assert rc == 0
    matches_df = pd.read_parquet(outdir / "v1" / "matches.parquet")
    assert set(matches_df["match_id"]) == {"edge"}
    report = json.loads((outdir / "v1" / "report.json").read_text())
    assert report["matches_skipped_out_of_scope"] == 0


def test_filter_matches_by_scope_dateless_match_skipped():
    # Under a floor, a dateless match has no chronological position and
    # is out of scope; with no floor it is kept (as today).
    dateless = _make_match("d", date=None)
    dated = _make_match("n", date=datetime(2026, 7, 15))
    kept, skipped = materialize.filter_matches_by_scope(
        [dateless, dated], date(2026, 4, 1)
    )
    assert [m.match_id for m in kept] == ["n"]
    assert skipped == 1
    kept, skipped = materialize.filter_matches_by_scope(
        [dateless, dated], None
    )
    assert [m.match_id for m in kept] == ["d", "n"]
    assert skipped == 0


# --------------------------------------------------------------------------
# event_scopes (M47.1a) — isolated scoped versions
# --------------------------------------------------------------------------


def _event_scope_config(scope):
    """Build a Config carrying one ``world2026`` event scope.

    Args:
        scope: :class:`utils.config.EventScope` to expose under
            ``event_scopes["world2026"]``.

    Returns:
        A :class:`utils.config.Config` with the one-event base era and
        ``event_scopes={"world2026": scope}``.

    Raises:
        Nothing.
    """
    eras = (
        Era(
            name="2026-abyss",
            start=date(2026, 8, 17),
            end=None,
            map_pool=("Abyss", "Ascent"),
        ),
    )
    return Config(
        region="emea",
        eras=eras,
        active_era=eras[0],
        event_urls=(
            "https://www.vlr.gg/event/matches/100/a/?group=completed",
        ),
        event_scopes={"world2026": scope},
    )


def _make_scope(cache_db, events, exclude_showmatches=False):
    """Build a real EventScope for materialize scope tests.

    Args:
        cache_db: Path of the scope cache DB.
        events: Sequence of ``(id, name, region)`` triples.
        exclude_showmatches: Value of the scope's showmatch flag.

    Returns:
        A :class:`utils.config.EventScope` named ``world2026`` whose
        events have synthetic vlr.gg URLs containing their ids.

    Raises:
        Nothing.
    """
    from utils.config import EventScope, ScopeEvent

    scope_events = tuple(
        ScopeEvent(
            id=event_id,
            name=name,
            region=region,
            url=(
                f"https://www.vlr.gg/event/matches/{event_id}/"
                "slug/?group=completed"
            ),
        )
        for event_id, name, region in events
    )
    return EventScope(
        name="world2026",
        cache_db=cache_db,
        events=scope_events,
        exclude_showmatches=exclude_showmatches,
    )


def test_filter_matches_by_events_keeps_allowed_and_counts_rest():
    # Only allowlisted event names survive; every dropped match is
    # counted under its event_name, and a dateless match follows event
    # membership only.
    a = _make_match("a", event_name="Event A", date=None)
    b = _make_match("b", event_name="Event B")
    x1 = _make_match("x1", event_name="Out X")
    x2 = _make_match("x2", event_name="Out X")
    kept, skipped = materialize.filter_matches_by_events(
        [a, b, x1, x2], ["Event A", "Event B"]
    )
    assert [m.match_id for m in kept] == ["a", "b"]
    assert skipped == {"Out X": 2}


def test_build_matches_table_region_by_event_and_errors():
    # region_by_event maps each row by event_name; a missing name and
    # the region+region_by_event combination both raise ValueError.
    m1 = _make_match("1", event_name="Event A")
    m2 = _make_match("2", event_name="Event B")
    df, _ = materialize.build_matches_table(
        [m1, m2], region_by_event={"Event A": "emea", "Event B": "china"}
    )
    assert list(df["region"]) == ["emea", "china"]
    with pytest.raises(ValueError, match="missing"):
        materialize.build_matches_table(
            [m1], region_by_event={"Event B": "china"}
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        materialize.build_matches_table(
            [m1], region="emea", region_by_event={"Event A": "emea"}
        )


def test_main_scoped_filters_events_tags_regions_and_reports(
    tmp_path, caplog
):
    # Scoped main uses the scope's own cache DB, drops out-of-scope
    # events, tags each event's region, adds the scope report block,
    # and exits 0 when every configured event has matches.
    caplog.set_level(logging.INFO)
    db = tmp_path / "scope.sqlite3"
    outdir = tmp_path / "out"
    scope = _make_scope(
        db,
        [
            (100, "Event A", "emea"),
            (200, "Event B", "china"),
        ],
    )
    cache.set_cached_match(
        _make_match(
            "1", event_name="Event A", scores=[(13, 11)],
            player_stats=True,
        ),
        db_path=db,
    )
    cache.set_cached_match(
        _make_match("2", event_name="Event B", scores=[(13, 9)]),
        db_path=db,
    )
    cache.set_cached_match(
        _make_match("3", event_name="Out Event", scores=[(13, 7)]),
        db_path=db,
    )
    rc = materialize.main(
        ["--output-dir", str(outdir), "--version", "world2026"],
        config=_event_scope_config(scope),
    )
    assert rc == 0
    version_dir = outdir / "world2026"
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    assert set(matches_df["match_id"]) == {"1", "2"}
    assert list(matches_df["region"]) == ["emea", "china"]
    report = json.loads((version_dir / "report.json").read_text())
    scope_block = report["scope"]
    assert scope_block["name"] == "world2026"
    assert not scope_block["cache_db"].startswith("/")
    assert scope_block["cache_db"].endswith("scope.sqlite3")
    assert scope_block["events"] == [
        {"id": 100, "name": "Event A", "region": "emea", "matches": 1},
        {"id": 200, "name": "Event B", "region": "china", "matches": 1},
    ]
    assert scope_block["matches_by_region"] == {"emea": 1, "china": 1}
    assert scope_block["matches_skipped_out_of_scope_event"] == 1
    assert scope_block["skipped_event_names"] == ["Out Event"]
    assert scope_block["events_without_matches"] == []
    assert "Out Event" in caplog.text


def test_main_scoped_empty_event_returns_4(tmp_path, caplog):
    # One configured event has no materialised match: everything is
    # still written, ERROR names it, and main returns 4.
    caplog.set_level(logging.INFO)
    db = tmp_path / "scope.sqlite3"
    outdir = tmp_path / "out"
    scope = _make_scope(
        db,
        [
            (100, "Event A", "emea"),
            (200, "Event B", "pacific"),
        ],
    )
    cache.set_cached_match(
        _make_match("1", event_name="Event A", scores=[(13, 11)]),
        db_path=db,
    )
    rc = materialize.main(
        ["--output-dir", str(outdir), "--version", "world2026"],
        config=_event_scope_config(scope),
    )
    assert rc == 4
    report = json.loads(
        (outdir / "world2026" / "report.json").read_text()
    )
    assert report["scope"]["events_without_matches"] == [200]
    assert report["scope"]["matches_by_region"] == {
        "emea": 1,
        "pacific": 0,
    }
    assert "Event B" in caplog.text


def test_main_non_scoped_report_has_no_scope_key(tmp_path):
    # A version that is not an event scope keeps the old report shape:
    # no "scope" key and region still comes from config.region.
    db = tmp_path / "cache.sqlite3"
    outdir = tmp_path / "out"
    cache.set_cached_match(
        _make_match("1", scores=[(13, 11)]), db_path=db
    )
    rc = materialize.main(
        [
            "--db-path", str(db),
            "--output-dir", str(outdir),
            "--version", "v1",
        ],
        config=_scope_config(None),
    )
    assert rc == 0
    report = json.loads((outdir / "v1" / "report.json").read_text())
    assert "scope" not in report
    matches_df = pd.read_parquet(outdir / "v1" / "matches.parquet")
    assert list(matches_df["region"]) == ["emea"]


# --------------------------------------------------------------------------
# registry-extended scopes (P37)
# --------------------------------------------------------------------------


def _member(event_id, name, region, *, required=True):
    """Build one ``ScopeMember`` for id-membership tests.

    Args:
        event_id: Numeric event id.
        name: Member event name.
        region: Member region string.
        required: Whether zero matches for the member is an error.

    Returns:
        A :class:`drivers.event_registry.ScopeMember`.

    Raises:
        Nothing.
    """
    from drivers.event_registry import ScopeMember

    return ScopeMember(
        id=event_id,
        name=name,
        region=region,
        completed_url=(
            f"https://www.vlr.gg/event/matches/{event_id}/slug/"
            "?group=completed"
        ),
        required=required,
        refresh_listing=True,
        scrape=True,
    )


def test_filter_matches_by_members_id_name_fallback_and_mismatch(caplog):
    # Id-matched matches keep their member's region even when the page
    # name differs (counted as a mismatch); a None event_id falls back
    # to name; unknown ids and names are skipped.
    caplog.set_level(logging.WARNING)
    members = [
        _member(100, "Event A", "emea"),
        _member(200, "Event B", "china", required=False),
    ]
    m1 = _make_match("1", event_name="Page B")
    m1.event_id = 200
    m2 = _make_match("2", event_name="Event A")
    m3 = _make_match("3", event_name="Event A")
    m3.event_id = 999
    m4 = _make_match("4", event_name="Out")
    kept, skipped, regions, mismatches = (
        materialize.filter_matches_by_members(
            [m1, m2, m3, m4], members
        )
    )
    assert [m.match_id for m in kept] == ["1", "2"]
    assert regions == {"1": "china", "2": "emea"}
    assert skipped == {"Event A": 1, "Out": 1}
    assert mismatches == {"Event B": {"Page B": 1}}
    assert "Page B" in caplog.text


def test_build_matches_table_region_by_match_id_precedence():
    # region_by_match_id wins over region_by_event per match and
    # raises when a match id is absent.
    m = _make_match("1", event_name="Event A")
    df, _ = materialize.build_matches_table(
        [m], region_by_match_id={"1": "china"}
    )
    assert list(df["region"]) == ["china"]
    df, _ = materialize.build_matches_table(
        [m],
        region_by_event={"Event A": "emea"},
        region_by_match_id={"1": "china"},
    )
    assert list(df["region"]) == ["china"]
    with pytest.raises(ValueError, match="region_by_match_id"):
        materialize.build_matches_table(
            [m], region_by_match_id={"2": "china"}
        )


def _extended_scope_config(scope):
    """Build a Config exposing ``scope`` under ``event_scopes["world"]``.

    Args:
        scope: The extended :class:`utils.config.EventScope`.

    Returns:
        A :class:`utils.config.Config` with only the world scope.

    Raises:
        Nothing.
    """
    eras = (
        Era(
            name="2026-abyss",
            start=date(2026, 8, 17),
            end=None,
            map_pool=("Abyss", "Ascent"),
        ),
    )
    return Config(
        region="emea",
        eras=eras,
        active_era=eras[0],
        event_urls=(
            "https://www.vlr.gg/event/matches/100/a/?group=completed",
        ),
        event_scopes={"world": scope},
    )


def _write_extended_registry(tmp_path, events):
    """Write a tmp registry JSON for extended-scope main tests.

    Args:
        tmp_path: The pytest temporary directory.
        events: Sequence of ``(id, name, region, status)`` tuples.

    Returns:
        The written registry path.

    Raises:
        Nothing expected; propagates file-write errors.
    """
    payload = {
        "schema_version": 1,
        "events": [
            {
                "id": event_id,
                "slug": f"event-{event_id}",
                "name": name,
                "region": region,
                "kind": "regional",
                "season": 2027,
                "status": status,
                "source": "discovered",
            }
            for event_id, name, region, status in events
        ],
    }
    path = tmp_path / "tracked.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_main_extended_scope_reports_required_and_mismatches(
    tmp_path, caplog
):
    # The extended scope keeps id-matched matches by id, reports
    # required flags and mismatches, and a zero-match non-required
    # member is not exit 4.
    caplog.set_level(logging.INFO)
    from utils.config import EventScope, ScopeEvent

    db = tmp_path / "world.sqlite3"
    seed = EventScope(
        name="world",
        cache_db=db,
        events=(
            ScopeEvent(
                id=100,
                name="Event A",
                region="emea",
                url=(
                    "https://www.vlr.gg/event/matches/100/a/"
                    "?group=completed"
                ),
            ),
        ),
        tracked_events_version="world",
    )
    registry = _write_extended_registry(
        tmp_path,
        [
            (200, "Event B", "china", "completed"),
            (300, "Event C", "pacific", "upcoming"),
        ],
    )
    m1 = _make_match("1", event_name="Event A", scores=[(13, 11)])
    m1.event_id = 100
    m2 = _make_match("2", event_name="Page B", scores=[(13, 9)])
    m2.event_id = 200
    cache.set_cached_match(m1, db_path=db)
    cache.set_cached_match(m2, db_path=db)
    outdir = tmp_path / "out"
    rc = materialize.main(
        [
            "--output-dir", str(outdir),
            "--version", "world",
            "--tracked-events", str(registry),
        ],
        config=_extended_scope_config(seed),
    )
    assert rc == 0
    version_dir = outdir / "world"
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    assert list(matches_df["region"]) == ["emea", "china"]
    report = json.loads((version_dir / "report.json").read_text())
    block = report["scope"]
    assert block["events"] == [
        {
            "id": 100,
            "name": "Event A",
            "region": "emea",
            "matches": 1,
            "required": True,
        },
        {
            "id": 200,
            "name": "Event B",
            "region": "china",
            "matches": 1,
            "required": True,
        },
        {
            "id": 300,
            "name": "Event C",
            "region": "pacific",
            "matches": 0,
            "required": False,
        },
    ]
    assert block["events_without_matches"] == []
    assert block["event_name_mismatches"] == {
        "Event B": {"Page B": 1}
    }
    assert "non-required event" in caplog.text


def test_main_extended_scope_missing_required_returns_4(tmp_path):
    # A zero-match required registry event returns 4.
    from utils.config import EventScope, ScopeEvent

    db = tmp_path / "world.sqlite3"
    seed = EventScope(
        name="world",
        cache_db=db,
        events=(
            ScopeEvent(
                id=100,
                name="Event A",
                region="emea",
                url=(
                    "https://www.vlr.gg/event/matches/100/a/"
                    "?group=completed"
                ),
            ),
        ),
        tracked_events_version="world",
    )
    registry = _write_extended_registry(
        tmp_path, [(200, "Event B", "china", "completed")]
    )
    m1 = _make_match("1", event_name="Event A", scores=[(13, 11)])
    m1.event_id = 100
    cache.set_cached_match(m1, db_path=db)
    outdir = tmp_path / "out"
    rc = materialize.main(
        [
            "--output-dir", str(outdir),
            "--version", "world",
            "--tracked-events", str(registry),
        ],
        config=_extended_scope_config(seed),
    )
    assert rc == 4
    report = json.loads(
        (outdir / "world" / "report.json").read_text()
    )
    assert report["scope"]["events_without_matches"] == [200]


def test_main_extended_scope_missing_optional_returns_0(tmp_path):
    # A zero-match non-required event alone does not fail the run.
    from utils.config import EventScope, ScopeEvent

    db = tmp_path / "world.sqlite3"
    seed = EventScope(
        name="world",
        cache_db=db,
        events=(
            ScopeEvent(
                id=100,
                name="Event A",
                region="emea",
                url=(
                    "https://www.vlr.gg/event/matches/100/a/"
                    "?group=completed"
                ),
            ),
        ),
        tracked_events_version="world",
    )
    registry = _write_extended_registry(
        tmp_path, [(300, "Event C", "pacific", "upcoming")]
    )
    m1 = _make_match("1", event_name="Event A", scores=[(13, 11)])
    m1.event_id = 100
    cache.set_cached_match(m1, db_path=db)
    outdir = tmp_path / "out"
    rc = materialize.main(
        [
            "--output-dir", str(outdir),
            "--version", "world",
            "--tracked-events", str(registry),
        ],
        config=_extended_scope_config(seed),
    )
    assert rc == 0
    report = json.loads(
        (outdir / "world" / "report.json").read_text()
    )
    assert report["scope"]["events_without_matches"] == []


def test_main_extended_scope_invalid_registry_returns_2(tmp_path):
    # An invalid registry aborts with 2 before reading the cache.
    from utils.config import EventScope, ScopeEvent

    db = tmp_path / "world.sqlite3"
    seed = EventScope(
        name="world",
        cache_db=db,
        events=(
            ScopeEvent(
                id=100,
                name="Event A",
                region="emea",
                url=(
                    "https://www.vlr.gg/event/matches/100/a/"
                    "?group=completed"
                ),
            ),
        ),
        tracked_events_version="world",
    )
    outdir = tmp_path / "out"
    rc = materialize.main(
        [
            "--output-dir", str(outdir),
            "--version", "world",
            "--tracked-events", str(tmp_path / "missing.json"),
        ],
        config=_extended_scope_config(seed),
    )
    assert rc == 2
    assert not (outdir / "world").exists()


# --------------------------------------------------------------------------
# showmatch exclusion (M47a D3)
# --------------------------------------------------------------------------


def test_filter_matches_by_showmatch_prefix_only():
    # A series_stage starting with "showmatch" (stripped, any case) is
    # dropped; a stage merely containing "show" mid-string is kept.
    m1 = _make_match("1")
    m1.series_stage = "  ShowMatch: Main Event "
    m2 = _make_match("2")
    m2.series_stage = "Playoffs: Show-down"
    m3 = _make_match("3")
    m3.series_stage = None
    kept, dropped = materialize.filter_matches_by_showmatch([m1, m2, m3])
    assert [m.match_id for m in kept] == ["2", "3"]
    assert dropped == ["1"]


def test_main_scope_exclude_showmatches_drops_and_counts(tmp_path, caplog):
    # With exclude_showmatches true the showmatch is dropped, counted
    # under the new report key, and its id logged at INFO.
    caplog.set_level(logging.INFO)
    db = tmp_path / "scope.sqlite3"
    outdir = tmp_path / "out"
    scope = _make_scope(
        db, [(100, "Event A", "emea")], exclude_showmatches=True
    )
    cache.set_cached_match(
        _make_match("1", event_name="Event A", scores=[(13, 11)]),
        db_path=db,
    )
    show = _make_match("2", event_name="Event A", scores=[(13, 9)])
    show.series_stage = "Showmatch: Main Event"
    cache.set_cached_match(show, db_path=db)
    kept = _make_match("3", event_name="Event A", scores=[(13, 7)])
    kept.series_stage = "Playoffs: Show-down"
    cache.set_cached_match(kept, db_path=db)
    rc = materialize.main(
        ["--output-dir", str(outdir), "--version", "world2026"],
        config=_event_scope_config(scope),
    )
    assert rc == 0
    version_dir = outdir / "world2026"
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    assert set(matches_df["match_id"]) == {"1", "3"}
    report = json.loads((version_dir / "report.json").read_text())
    assert report["matches_skipped_showmatch"] == 1
    assert report["scope"]["matches_by_region"] == {"emea": 2}
    assert "skipped 1 showmatch(es)" in caplog.text
    assert "2" in caplog.text


def test_main_scope_without_exclude_showmatches_keeps_showmatch(tmp_path):
    # Without the flag the showmatch is kept and the report has no
    # matches_skipped_showmatch key (byte-identical to today's shape).
    db = tmp_path / "scope.sqlite3"
    outdir = tmp_path / "out"
    scope = _make_scope(db, [(100, "Event A", "emea")])
    cache.set_cached_match(
        _make_match("1", event_name="Event A", scores=[(13, 11)]),
        db_path=db,
    )
    show = _make_match("2", event_name="Event A", scores=[(13, 9)])
    show.series_stage = "Showmatch: Main Event"
    cache.set_cached_match(show, db_path=db)
    rc = materialize.main(
        ["--output-dir", str(outdir), "--version", "world2026"],
        config=_event_scope_config(scope),
    )
    assert rc == 0
    version_dir = outdir / "world2026"
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    assert set(matches_df["match_id"]) == {"1", "2"}
    report = json.loads((version_dir / "report.json").read_text())
    assert "matches_skipped_showmatch" not in report
