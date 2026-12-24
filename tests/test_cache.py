"""Tests for scraper.cache (SQLite page/match caching)."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from scraper import cache
from scraper.models import IllegalScoreError, MapResult, Match, Team


def make_match(match_id="1001", url="https://www.vlr.gg/1001/alpha-vs-beta"):
    return Match(
        match_id=match_id,
        url=url,
        event_name="Test Event",
        date=datetime(2026, 7, 15, 11, 0, 0),
        team1=Team(name="Alpha", team_id="1"),
        team2=Team(name="Beta", team_id="2"),
        team1_score=2,
        team2_score=1,
        best_of="Bo3",
        maps=[
            MapResult(map_name="Split", team1_score=13, team2_score=11, winner="Alpha", duration="41:10"),
            MapResult(map_name="Ascent", team1_score=10, team2_score=13, winner="Beta", duration="45:26"),
        ],
        status="completed",
    )


def test_get_connection_creates_db_and_tables(tmp_path):
    db = tmp_path / "nested" / "dir" / "test.sqlite3"
    conn = cache.get_connection(db)
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    finally:
        conn.close()
    assert {"pages", "matches"} <= tables
    assert db.exists()


def test_page_round_trip(tmp_path):
    db = tmp_path / "c.sqlite3"
    cache.set_cached_page("https://www.vlr.gg/x", "<html>hello</html>", db_path=db)
    assert cache.get_cached_page("https://www.vlr.gg/x", db_path=db) == "<html>hello</html>"


def test_page_miss_returns_none(tmp_path):
    db = tmp_path / "c.sqlite3"
    assert cache.get_cached_page("https://www.vlr.gg/nope", db_path=db) is None


def test_set_page_overwrites(tmp_path):
    db = tmp_path / "c.sqlite3"
    cache.set_cached_page("https://www.vlr.gg/x", "one", db_path=db)
    cache.set_cached_page("https://www.vlr.gg/x", "two", db_path=db)
    assert cache.get_cached_page("https://www.vlr.gg/x", db_path=db) == "two"


def test_match_round_trip(tmp_path):
    db = tmp_path / "c.sqlite3"
    match = make_match()
    cache.set_cached_match(match, db_path=db)
    got = cache.get_cached_match(match.match_id, db_path=db)
    assert got == match
    assert got.date == match.date
    assert got.maps == match.maps
    assert got.team1 == match.team1


def test_match_miss_returns_none(tmp_path):
    db = tmp_path / "c.sqlite3"
    assert cache.get_cached_match("does-not-exist", db_path=db) is None


def test_match_corrupt_row_treated_as_miss(tmp_path):
    db = tmp_path / "c.sqlite3"
    conn = cache.get_connection(db)
    try:
        conn.execute(
            "INSERT INTO matches (match_id, url, data, cached_at) VALUES (?, ?, ?, ?)",
            ("1", "https://x", "{not json", "2026-01-01T00:00:00+00:00"),
        )
        conn.commit()
    finally:
        conn.close()
    assert cache.get_cached_match("1", db_path=db) is None


def test_match_illegal_score_row_propagates_value_error(tmp_path):
    # A cached row that deserializes but fails score validity (13-12
    # with a declared winner is an illegal OT scoreline) is a genuine
    # data problem, not a corrupt row: it must raise loudly instead of
    # being silently treated as a cache miss (which would force a full
    # re-fetch and re-parse on every call).
    db = tmp_path / "c.sqlite3"
    conn = cache.get_connection(db)
    try:
        conn.execute(
            "INSERT INTO matches (match_id, url, data, cached_at) VALUES (?, ?, ?, ?)",
            (
                "1",
                "https://x",
                json.dumps(
                    {
                        "match_id": "1",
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
    with pytest.raises(IllegalScoreError):
        cache.get_cached_match("1", db_path=db)


def test_match_corrupt_date_row_treated_as_miss(tmp_path):
    # A cached row whose "date" field is not a valid ISO-8601 string
    # is corrupt (ValueError from datetime.fromisoformat), not a
    # score-validity failure: it must be treated as a miss so the
    # caller re-fetches instead of crashing on a bad row.
    db = tmp_path / "c.sqlite3"
    conn = cache.get_connection(db)
    try:
        conn.execute(
            "INSERT INTO matches (match_id, url, data, cached_at) VALUES (?, ?, ?, ?)",
            (
                "1",
                "https://x",
                json.dumps(
                    {
                        "match_id": "1",
                        "url": "https://x",
                        "event_name": "Test Event",
                        "date": "not-a-real-date",
                        "team1": {"name": "Alpha", "team_id": "1"},
                        "team2": {"name": "Beta", "team_id": "2"},
                        "team1_score": 1,
                        "team2_score": 0,
                        "best_of": "Bo3",
                        "maps": [],
                        "status": "completed",
                    }
                ),
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()
    assert cache.get_cached_match("1", db_path=db) is None


def test_match_overwrite_updates(tmp_path):
    db = tmp_path / "c.sqlite3"
    cache.set_cached_match(make_match("1"), db_path=db)
    cache.set_cached_match(make_match("1", url="https://www.vlr.gg/1/new-url"), db_path=db)
    got = cache.get_cached_match("1", db_path=db)
    assert got.url == "https://www.vlr.gg/1/new-url"


# Match.series_stage round-trips through cache serialization.
def test_match_series_stage_round_trip(tmp_path):
    db = tmp_path / "c.sqlite3"
    match = make_match()
    match.series_stage = "Playoffs: Grand Final"
    cache.set_cached_match(match, db_path=db)
    got = cache.get_cached_match(match.match_id, db_path=db)
    assert got == match
    assert got.series_stage == "Playoffs: Grand Final"


# Older cached dicts without series_stage load as None.
def test_match_from_dict_without_series_stage_is_none():
    data = make_match().to_dict()
    assert data["series_stage"] is None
    del data["series_stage"]
    match = Match.from_dict(data)
    assert match.series_stage is None


# Match.event_id round-trips through cache serialization.
def test_match_event_id_round_trip(tmp_path):
    db = tmp_path / "c.sqlite3"
    match = make_match()
    match.event_id = 2976
    cache.set_cached_match(match, db_path=db)
    got = cache.get_cached_match(match.match_id, db_path=db)
    assert got == match
    assert got.event_id == 2976


# Older cached dicts without event_id load as None.
def test_match_from_dict_without_event_id_is_none():
    data = make_match().to_dict()
    assert data["event_id"] is None
    del data["event_id"]
    match = Match.from_dict(data)
    assert match.event_id is None


# A non-int, non-None event_id is rejected as a corrupt row.
@pytest.mark.parametrize("bad", ["2976", 2976.0, True])
def test_match_from_dict_bad_event_id_raises_type_error(bad):
    data = make_match().to_dict()
    data["event_id"] = bad
    with pytest.raises(TypeError):
        Match.from_dict(data)


def test_list_cached_match_ids_empty_db(tmp_path):
    # A fresh cache has no matches: the bulk id listing returns an
    # empty list rather than raising.
    db = tmp_path / "c.sqlite3"
    assert cache.list_cached_match_ids(db_path=db) == []


def test_list_cached_match_ids_returns_all_stored_ids(tmp_path):
    # After storing two matches, the bulk id listing returns both ids.
    # Asserted set-wise (content, not order): the docstring promises a
    # complete set of ids, not a particular sequence.
    db = tmp_path / "c.sqlite3"
    cache.set_cached_match(make_match("1001"), db_path=db)
    cache.set_cached_match(make_match("1002"), db_path=db)
    assert set(cache.list_cached_match_ids(db_path=db)) == {"1001", "1002"}


def test_list_cached_match_ids_after_overwrite_no_duplicate(tmp_path):
    # Overwriting a match (the same match_id upserted again) must not
    # duplicate its id in the bulk listing — the matches table keys on
    # match_id, so a re-store replaces the row in place.
    db = tmp_path / "c.sqlite3"
    cache.set_cached_match(make_match("1001"), db_path=db)
    cache.set_cached_match(make_match("1001"), db_path=db)
    assert cache.list_cached_match_ids(db_path=db) == ["1001"]


def test_is_stale_no_ttl_never_stale():
    assert cache.is_stale(None, None) is False
    assert cache.is_stale(
        datetime.now(timezone.utc), None  # noqa: UP017
    ) is False


def test_is_stale_missing_timestamp_is_stale():
    assert cache.is_stale(None, 60) is True


def test_is_stale_fresh_within_ttl():
    now = datetime.now(timezone.utc)  # noqa: UP017
    assert cache.is_stale(now, 60) is False
    assert cache.is_stale(now.isoformat(), 60) is False


def test_is_stale_past_ttl():
    old = (
        datetime.now(timezone.utc)  # noqa: UP017
        - timedelta(seconds=120)
    )
    assert cache.is_stale(old, 60) is True
    assert cache.is_stale(old.isoformat(), 60) is True


def test_is_stale_naive_timestamp_assumed_utc():
    # A naive timestamp in the past still counts as stale.
    naive = (
        datetime.now(timezone.utc).replace(tzinfo=None)  # noqa: UP017
        - timedelta(seconds=120)
    )
    assert cache.is_stale(naive, 60) is True


# P42 D14: upcoming_state table and accessors.
def test_get_connection_creates_upcoming_state_table(tmp_path):
    db = tmp_path / "c.sqlite3"
    conn = cache.get_connection(db)
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    finally:
        conn.close()
    assert {"pages", "matches", "upcoming_state"} <= tables


def test_upcoming_state_round_trip_and_keys_filter(tmp_path):
    db = tmp_path / "c.sqlite3"
    cache.set_upcoming_state(
        {
            "match:1": {
                "fingerprint": "abc",
                "data": {"match_id": "1", "best_of": "Bo3"},
                "fetched_at": "2027-01-11T03:00:00",
            },
            "listing:https://x": {
                "fingerprint": None,
                "data": {"item_count": 0},
                "fetched_at": "2027-01-11T03:00:00",
            },
        },
        db_path=db,
    )
    all_rows = cache.get_upcoming_state(db_path=db)
    assert set(all_rows) == {"match:1", "listing:https://x"}
    assert all_rows["match:1"] == {
        "fingerprint": "abc",
        "data": {"match_id": "1", "best_of": "Bo3"},
        "fetched_at": "2027-01-11T03:00:00",
    }
    assert all_rows["listing:https://x"]["fingerprint"] is None
    only = cache.get_upcoming_state(["match:1"], db_path=db)
    assert set(only) == {"match:1"}
    assert cache.get_upcoming_state([], db_path=db) == {}
    assert cache.get_upcoming_state(["missing"], db_path=db) == {}


def test_upcoming_state_overwrite_updates_row(tmp_path):
    db = tmp_path / "c.sqlite3"
    cache.set_upcoming_state(
        {
            "match:1": {
                "fingerprint": "old",
                "data": "not_upcoming",
                "fetched_at": "2027-01-11T03:00:00",
            }
        },
        db_path=db,
    )
    cache.set_upcoming_state(
        {
            "match:1": {
                "fingerprint": "new",
                "data": {"match_id": "1"},
                "fetched_at": "2027-01-11T04:00:00",
            }
        },
        db_path=db,
    )
    row = cache.get_upcoming_state(["match:1"], db_path=db)["match:1"]
    assert row["fingerprint"] == "new"
    assert row["data"] == {"match_id": "1"}
    assert row["fetched_at"] == "2027-01-11T04:00:00"


def test_upcoming_state_corrupt_data_row_treated_as_missing(tmp_path):
    db = tmp_path / "c.sqlite3"
    conn = cache.get_connection(db)
    try:
        conn.execute(
            "INSERT INTO upcoming_state "
            "(key, fingerprint, data, fetched_at) VALUES (?, ?, ?, ?)",
            ("match:1", None, "{not json", "2027-01-11T03:00:00"),
        )
        conn.commit()
    finally:
        conn.close()
    assert cache.get_upcoming_state(db_path=db) == {}


def test_upcoming_state_does_not_leak_into_match_cache(tmp_path):
    # The fixture-scraper state table is never read by get_cached_match.
    db = tmp_path / "c.sqlite3"
    cache.set_upcoming_state(
        {
            "match:1": {
                "fingerprint": "f",
                "data": make_match("1").to_dict(),
                "fetched_at": "2027-01-11T03:00:00",
            }
        },
        db_path=db,
    )
    assert cache.get_cached_match("1", db_path=db) is None


def test_get_cached_page_with_time_round_trip(tmp_path):
    # The accessor returns the cached HTML plus the stored fetched_at.
    db = tmp_path / "c.sqlite3"
    cache.set_cached_page("https://www.vlr.gg/team/1/", "<b>x</b>", db_path=db)
    got = cache.get_cached_page_with_time(
        "https://www.vlr.gg/team/1/", db_path=db
    )
    assert got is not None
    html, fetched_at = got
    assert html == "<b>x</b>"
    assert isinstance(fetched_at, str) and fetched_at


def test_get_cached_page_with_time_miss_returns_none(tmp_path):
    # A missing URL returns None.
    db = tmp_path / "c.sqlite3"
    assert (
        cache.get_cached_page_with_time(
            "https://www.vlr.gg/team/none/", db_path=db
        )
        is None
    )


def test_list_cached_page_urls_empty_db(tmp_path):
    # A fresh cache has no pages: the bulk URL listing returns [].
    db = tmp_path / "c.sqlite3"
    assert cache.list_cached_page_urls(db_path=db) == []


def test_list_cached_page_urls_sorted_ascending(tmp_path):
    # Every stored page URL is returned, sorted ascending.
    db = tmp_path / "c.sqlite3"
    urls = [
        "https://www.vlr.gg/3/c",
        "https://www.vlr.gg/1/a",
        "https://www.vlr.gg/2/b",
    ]
    for url in urls:
        cache.set_cached_page(url, "<html></html>", db_path=db)
    assert cache.list_cached_page_urls(db_path=db) == sorted(urls)
