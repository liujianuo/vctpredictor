"""Tests for drivers.resolve_pre_debut_identities (M55a).

All synthetic: tiny matches/player_map_stats/team_identities frames and
injected fetch/robots/sleep/clock seams. No network and no slow marker.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pandas as pd
import pytest

from drivers import identity_keys
from drivers import resolve_pre_debut_identities as rpd
from scraper import cache as scraper_cache
from scraper import teams as scraper_teams
from scraper import vlr


def _side_roster_rows(match_id, team_name, ids):
    """Build player_map_stats rows for one side's first map.

    Args:
        match_id: The match id.
        team_name: The side's team name.
        ids: The player ids to emit (may be fewer than five for an
            incomplete roster).

    Returns:
        A list of pms row dicts with map_index 0.

    Raises:
        Nothing.
    """
    return [
        {
            "match_id": match_id,
            "map_index": 0,
            "player_id": pid,
            "team_name": team_name,
        }
        for pid in ids
    ]


def _mk_tables(match_specs):
    """Build synthetic matches/pms/identities DataFrames.

    Args:
        match_specs: A list of dicts with ``match_id``, ``date`` and
            ``sides`` (two dicts each with ``team_id``, ``team_name``,
            ``identity_id`` and ``roster`` list).

    Returns:
        A ``(matches_df, pms_df, identities_df)`` tuple.

    Raises:
        Nothing.
    """
    match_rows = []
    identity_rows = []
    pms_rows = []
    for spec in match_specs:
        side1, side2 = spec["sides"]
        match_rows.append(
            {
                "match_id": spec["match_id"],
                "date": spec["date"],
                "team1_id": side1["team_id"],
                "team1_name": side1["team_name"],
                "team2_id": side2["team_id"],
                "team2_name": side2["team_name"],
            }
        )
        for side_num, side in ((1, side1), (2, side2)):
            identity_rows.append(
                {
                    "match_id": spec["match_id"],
                    "side": side_num,
                    "team_id": side["team_id"],
                    "team_name": side["team_name"],
                    "team_identity_id": side["identity_id"],
                }
            )
            pms_rows.extend(
                _side_roster_rows(
                    spec["match_id"],
                    side["team_name"],
                    side["roster"],
                )
            )
    return (
        pd.DataFrame(match_rows),
        pd.DataFrame(pms_rows),
        pd.DataFrame(identity_rows),
    )


def _side(team_id, identity_id, roster, name=None):
    """Build one side spec dict for :func:`_mk_tables`.

    Args:
        team_id: The page/team id string.
        identity_id: The identity id string.
        roster: The starter player-id list (may be incomplete).
        name: Optional team display name (defaults to ``Team <id>``).

    Returns:
        The side spec dict.

    Raises:
        Nothing.
    """
    return {
        "team_id": team_id,
        "team_name": name or f"Team {team_id}",
        "identity_id": identity_id,
        "roster": roster,
    }


BASE_MATCH_SPECS = [
    {
        "match_id": "m1",
        "date": "2026-01-01",
        "sides": [
            _side("10", "id10", ["1", "2", "3", "4", "5"]),
            _side("90", "id90", ["900", "901", "902", "903", "904"]),
        ],
    },
    {
        "match_id": "m2",
        "date": "2026-02-01",
        "sides": [
            _side("12", "id12", ["60", "61", "62", "63", "64"]),
            _side("91", "id91", ["910", "911", "912", "913", "914"]),
        ],
    },
    {
        "match_id": "m3",
        "date": "2026-03-01",
        "sides": [
            _side("13", "id13", ["70", "71", "72", "73", "74"]),
            _side("92", "id92", ["920", "921", "922", "923", "924"]),
        ],
    },
    {
        "match_id": "m4",
        "date": "2026-04-01",
        "sides": [
            _side("14", "id14", ["75", "76", "77", "78", "79"]),
            _side("93", "id93", ["930", "931", "932", "933", "934"]),
        ],
    },
    {
        "match_id": "m5",
        "date": "2026-05-01",
        "sides": [
            _side("15", "id15", ["86", "87", "88", "89", "92"]),
            _side("94", "id94", ["940", "941", "942", "943", "944"]),
        ],
    },
    {
        "match_id": "m6",
        "date": "2026-06-01",
        "sides": [
            _side("16", "id16", ["95", "96", "97", "98", "99"]),
            _side("95", "id95", ["950", "951", "952", "953", "954"]),
        ],
    },
    {
        "match_id": "m7",
        "date": "2026-07-01",
        "sides": [
            _side("18", "id18", ["230", "231", "232", "233", "234"]),
            _side("96", "id96", ["960", "961", "962", "963", "964"]),
        ],
    },
    {
        "match_id": "m8",
        "date": "2026-08-01",
        "sides": [
            _side("20", "id20", ["200", "201", "202", "210", "211"]),
            _side("21", "id21", ["200", "201", "202", "220", "221"]),
        ],
    },
    {
        "match_id": "m9",
        "date": "2026-09-01",
        "sides": [
            _side("19", "id19", ["240", "241", "242", "243"]),
            _side("97", "id97", ["970", "971", "972", "973", "974"]),
        ],
    },
    {
        "match_id": "m10",
        "date": "2026-10-01",
        "sides": [
            _side("50", "id50", ["400", "401", "402", "403", "404"]),
            _side("98", "id98", ["980", "981", "982", "983", "984"]),
        ],
    },
    {
        "match_id": "m11",
        "date": "2026-11-01",
        "sides": [
            _side("51", "id51", ["500", "501", "502", "503", "504"]),
            _side("99", "id99", ["990", "991", "992", "993", "994"]),
        ],
    },
]


def _decide(match_specs, page_ids, starters, **kwargs):
    """Run the pure decision pipeline over synthetic tables.

    Args:
        match_specs: The match specs for :func:`_mk_tables`.
        page_ids: The fixture page ids.
        starters: Mapping page id -> starter id list (or ``None``).
        **kwargs: Optional ``overrides`` and ``split_enabled``.

    Returns:
        The entry list from :func:`decide_pre_debut`.

    Raises:
        Nothing.
    """
    matches, pms, identities = _mk_tables(match_specs)
    lookup = identity_keys.build_page_key_lookup(matches, identities)
    identity_rosters = rpd.identity_last_rosters(matches, pms, identities)
    page_sides = rpd.page_latest_sides(matches, identities)
    keys = identity_keys.identity_feature_keys(identities)
    rosters = {page: starters.get(page) for page in page_ids}
    fetched = {
        page: "2026-12-22T00:00:00"
        for page in page_ids
        if starters.get(page) is not None
    }
    names = {page: f"Team {page}" for page in page_ids}
    return rpd.decide_pre_debut(
        page_ids,
        names,
        rosters,
        fetched,
        identity_rosters,
        page_sides,
        keys,
        lookup,
        "2026-12-22T00:00:00",
        kwargs.get("overrides", {}),
        split_enabled=kwargs.get("split_enabled", True),
    )


def test_identity_last_rosters_and_page_sides():
    # The pure helpers pick each identity's latest complete roster and
    # each page's latest side; id19's incomplete roster is None.
    matches, pms, identities = _mk_tables(BASE_MATCH_SPECS)
    rosters = rpd.identity_last_rosters(matches, pms, identities)
    assert rosters["id10"]["roster"] == {
        "1", "2", "3", "4", "5",
    }
    assert rosters["id10"]["match_id"] == "m1"
    assert rosters["id10"]["team_id"] == "10"
    assert rosters["id19"]["roster"] is None
    sides = rpd.page_latest_sides(matches, identities)
    assert sides["10"]["identity"] == "id10"
    assert str(sides["10"]["date"]) == "2026-01-01 00:00:00"
    assert sides["19"]["identity"] == "id19"


def test_decide_all_roster_evidence_branches():
    # Every D2 branch in one dataset: keep, continue (with and without
    # own history), new (n=5 ov=2 and n=4 ov=1), inconclusive (own
    # incomplete roster, and max possible >= 3), no_evidence, debut
    # and the recency-tie ambiguous branch.
    page_ids = [
        "10", "11", "12", "13", "14", "15", "16", "17", "18", "19",
        "22", "23",
    ]
    starters = {
        "10": ["1", "2", "3", "90", "91"],
        "11": ["400", "401", "402", "490", "491"],
        "12": ["500", "501", "502", "590", "591"],
        "13": ["70", "71", "80", "81", "82"],
        "14": ["75", "83", "84", "85"],
        "15": ["86", "87", "93", "94"],
        "16": ["95", "100", "101"],
        "17": ["110", "111", "112", "113", "114"],
        "18": ["200", "201", "202", "203", "204"],
        "19": ["240", "241", "242", "243", "244"],
        "22": None,
        "23": [],
    }
    entries = {e["page_id"]: e for e in _decide(
        BASE_MATCH_SPECS, page_ids, starters
    )}
    assert entries["10"]["decision"] == "keep"
    assert entries["10"]["retained"] == 3
    assert entries["10"]["key"] is None
    assert entries["11"]["decision"] == "continue"
    assert entries["11"]["key"] == "50"
    assert entries["11"]["matched_identity"] == "id50"
    assert entries["11"]["matched_page"] == "50"
    assert entries["11"]["matched_team_name"] == "Team 50"
    assert entries["11"]["retained"] == 3
    assert entries["12"]["decision"] == "continue"
    assert entries["12"]["key"] == "51"
    assert entries["12"]["page_identity"] == "id12"
    assert entries["13"]["decision"] == "new"
    assert entries["13"]["key"] == "13@predebut"
    assert entries["13"]["retained"] == 2
    assert entries["14"]["decision"] == "new"
    assert entries["14"]["key"] == "14@predebut"
    assert entries["14"]["retained"] == 1
    assert entries["15"]["decision"] == "inconclusive"
    assert entries["15"]["key"] is None
    assert entries["16"]["decision"] == "inconclusive"
    assert entries["17"]["decision"] == "debut"
    assert entries["17"]["key"] is None
    assert entries["18"]["decision"] == "ambiguous"
    assert entries["18"]["key"] is None
    assert entries["19"]["decision"] == "inconclusive"
    assert entries["22"]["decision"] == "no_evidence"
    assert entries["23"]["decision"] == "no_evidence"


def test_decide_no_split_turns_new_into_inconclusive():
    # --no-split (split_enabled=False) turns the new decision into
    # inconclusive with no key.
    entries = {e["page_id"]: e for e in _decide(
        BASE_MATCH_SPECS,
        ["13", "14"],
        {
            "13": ["70", "71", "80", "81", "82"],
            "14": ["75", "83", "84", "85"],
        },
        split_enabled=False,
    )}
    assert entries["13"]["decision"] == "inconclusive"
    assert entries["13"]["key"] is None
    assert entries["14"]["decision"] == "inconclusive"


def test_decide_uniqueness_demotes_continue_vs_keep():
    # A continue page sharing the keep page's effective key is demoted
    # to conflict (key null); the keep page stays keep.
    specs = [
        {
            "match_id": "m1",
            "date": "2026-01-01",
            "sides": [
                _side("10", "id10", ["1", "2", "3", "4", "5"]),
                _side("90", "id90", ["900", "901", "902", "903",
                                     "904"]),
            ],
        },
    ]
    entries = {e["page_id"]: e for e in _decide(
        specs,
        ["10", "11"],
        {
            "10": ["1", "2", "3", "90", "91"],
            "11": ["1", "2", "3", "90", "91"],
        },
    )}
    assert entries["10"]["decision"] == "keep"
    assert entries["11"]["decision"] == "conflict"
    assert entries["11"]["key"] is None


def test_decide_uniqueness_demotes_two_continue_claimants():
    # Two continue pages targeting the same identity key are both
    # demoted to conflict.
    specs = [
        {
            "match_id": "m1",
            "date": "2026-01-01",
            "sides": [
                _side("10", "id10", ["1", "2", "3", "4", "5"]),
                _side("90", "id90", ["900", "901", "902", "903",
                                     "904"]),
            ],
        },
    ]
    entries = {e["page_id"]: e for e in _decide(
        specs,
        ["11", "12"],
        {
            "11": ["1", "2", "3", "90", "91"],
            "12": ["1", "2", "3", "90", "91"],
        },
    )}
    assert entries["11"]["decision"] == "conflict"
    assert entries["12"]["decision"] == "conflict"
    assert entries["11"]["key"] is None
    assert entries["12"]["key"] is None


def test_decide_overrides_each_action(caplog):
    # continue/new/ignore overrides beat roster evidence; an unresolved
    # continue source yields override_unresolved with a WARNING.
    page_ids = ["10", "13", "17", "18"]
    starters = {
        "10": ["1", "2", "3", "90", "91"],
        "13": ["70", "71", "80", "81", "82"],
        "17": ["110", "111", "112", "113", "114"],
        "18": ["200", "201", "202", "203", "204"],
    }
    overrides = {
        "10": {"action": "ignore", "reason": "manual keep"},
        "13": {"action": "continue", "from_page_id": "50",
               "reason": "same core"},
        "17": {"action": "new", "reason": "no history new"},
        "18": {"action": "continue", "from_page_id": "999",
               "reason": "missing source"},
    }
    caplog.set_level(logging.WARNING)
    entries = {e["page_id"]: e for e in _decide(
        BASE_MATCH_SPECS, page_ids, starters, overrides=overrides
    )}
    assert entries["10"]["decision"] == "keep"
    assert entries["10"]["source"] == "override"
    assert entries["13"]["decision"] == "continue"
    assert entries["13"]["key"] == "50"
    assert entries["13"]["matched_identity"] == "id50"
    assert entries["13"]["source"] == "override"
    assert entries["17"]["decision"] == "debut"
    assert entries["17"]["source"] == "override"
    assert entries["18"]["decision"] == "override_unresolved"
    assert entries["18"]["key"] is None
    assert entries["18"]["source"] == "override"
    assert "unresolved" in caplog.text


def test_decide_override_new_and_ignore_no_history():
    # override new on a page with no history is debut; ignore on a page
    # with history is keep.
    entries = {e["page_id"]: e for e in _decide(
        BASE_MATCH_SPECS,
        ["10", "17"],
        {
            "10": ["1", "2", "3", "90", "91"],
            "17": ["110", "111", "112", "113", "114"],
        },
        overrides={
            "10": {"action": "ignore", "reason": "ignore"},
            "17": {"action": "new", "reason": "no history"},
        },
    )}
    assert entries["10"]["decision"] == "keep"
    assert entries["17"]["decision"] == "debut"
    assert entries["17"]["source"] == "override"


def test_decide_override_continue_goes_through_uniqueness():
    # An override continue colliding with a keep page's effective key is
    # still demoted to conflict.
    entries = {e["page_id"]: e for e in _decide(
        BASE_MATCH_SPECS,
        ["10", "13"],
        {
            "10": ["1", "2", "3", "90", "91"],
            "13": ["70", "71", "80", "81", "82"],
        },
        overrides={
            "13": {"action": "continue", "from_page_id": "10",
                   "reason": "collision test"},
        },
    )}
    assert entries["13"]["decision"] == "conflict"
    assert entries["13"]["key"] is None


def _roster_html(ids, team_name=None):
    """Build a minimal team page HTML with the given starter ids.

    Args:
        ids: The starter player-id strings (role None).
        team_name: Optional team name for a ``.team-header`` block.

    Returns:
        The HTML string.

    Raises:
        Nothing.
    """
    header = ""
    if team_name is not None:
        header = (
            "<div class='team-header'><div class='team-header-name'>"
            f"<h1 class='wf-title'>{team_name}</h1></div></div>"
        )
    items = "".join(
        "<div class='team-roster-item'>"
        f"<a href='/player/{pid}/p'>"
        "<div class='team-roster-item-name-alias'>"
        f"P{pid}</div></a></div>"
        for pid in ids
    )
    return f"<html><body>{header}{items}</body></html>"


def _allow_robots():
    """Build an allow-all RobotFileParser.

    Returns:
        A parsed RobotFileParser allowing every URL.

    Raises:
        Nothing.
    """
    parser = RobotFileParser()
    parser.parse([])
    return parser


def _write_dataset(output_dir, version, match_specs):
    """Write synthetic parquet tables for the driver's loaders.

    Args:
        output_dir: The output dir parent (path-like).
        version: The version subdirectory name.
        match_specs: The match specs for :func:`_mk_tables`.

    Returns:
        The version directory path.

    Raises:
        OSError: If a parquet file cannot be written.
    """
    matches, pms, identities = _mk_tables(match_specs)
    version_dir = Path(output_dir) / version
    version_dir.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(version_dir / "matches.parquet", index=False)
    pms.to_parquet(
        version_dir / "player_map_stats.parquet", index=False
    )
    identities.to_parquet(
        version_dir / "team_identities.parquet", index=False
    )
    return version_dir


def _write_fixtures(path, page_ids, names=None):
    """Write an upcoming fixtures JSON with the given team ids.

    Args:
        path: Destination path.
        page_ids: Team ids, paired consecutively into fixtures.
        names: Optional page id -> display name mapping.

    Returns:
        Nothing.

    Raises:
        OSError: If the file cannot be written.
    """
    names = names or {}
    fixtures = []
    for index in range(0, len(page_ids), 2):
        team_a = page_ids[index]
        team_b = (
            page_ids[index + 1]
            if index + 1 < len(page_ids)
            else team_a
        )
        fixtures.append(
            {
                "match_id": str(9000 + index),
                "event": "Test Event",
                "scheduled_at": "2026-12-22T12:00:00",
                "best_of": "Bo3",
                "team_a_id": team_a,
                "team_b_id": team_b,
                "team_a_name": names.get(team_a),
                "team_b_name": names.get(team_b),
            }
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps({"fixtures": fixtures}), encoding="utf-8"
    )


def _set_fetched_at(cache_db, url, fetched_at):
    """Overwrite a cached page's fetched_at timestamp in the test DB.

    Args:
        cache_db: The SQLite cache DB path.
        url: The cached page URL.
        fetched_at: The ISO timestamp to store.

    Returns:
        Nothing.

    Raises:
        sqlite3.OperationalError: If the row cannot be updated.
    """
    conn = scraper_cache.get_connection(cache_db)
    try:
        conn.execute(
            "UPDATE pages SET fetched_at = ? WHERE url = ?",
            (fetched_at, url),
        )
        conn.commit()
    finally:
        conn.close()


def _run_driver(
    tmp_path,
    page_ids,
    *,
    fetch_page=None,
    robots=None,
    sleeps=None,
    cache_db=None,
    fixtures_path=None,
    overrides_path=None,
    ttl_hours=48.0,
    max_fetches=64,
    delay=1.0,
    offline=False,
    split_enabled=True,
    now=None,
    write_tables=True,
):
    """Call run_pre_debut with synthetic tables and fake seams.

    Args:
        tmp_path: The pytest tmp dir (the output dir).
        page_ids: Fixture page ids to write.
        fetch_page: Fake page fetcher (defaults to returning a roster).
        robots: Fake robots parser fetcher (defaults to allow-all).
        sleeps: List that records sleep calls (defaults to a new list).
        cache_db: Cache DB path (defaults to tmp/cache.sqlite3).
        fixtures_path: Fixtures file path (defaults to tmp/fixtures.json).
        overrides_path: Overrides path (defaults to a missing tmp file).
        ttl_hours: Cache TTL hours.
        max_fetches: Maximum page fetches.
        delay: Delay between HTTP requests.
        offline: Offline flag.
        split_enabled: Split-enabled flag.
        now: Fixed now callable (defaults to 2026-12-22T00:00:00).
        write_tables: Whether to write the base dataset tables.

    Returns:
        A ``(rc, fetch_calls, robot_calls, sleeps)`` tuple.

    Raises:
        Anything the driver raises (unexpected in tests).
    """
    if write_tables:
        _write_dataset(tmp_path, "v1", BASE_MATCH_SPECS)
    fixtures = fixtures_path or (tmp_path / "fixtures.json")
    if page_ids is not None:
        _write_fixtures(fixtures, page_ids)
    if cache_db is None:
        cache_db = tmp_path / "cache.sqlite3"
    if sleeps is None:
        sleeps = []
    fetch_calls = []
    robot_calls = []

    def real_fake_fetch(url):
        """Record a fetch and return a roster HTML page.

        Args:
            url: The requested team page URL.

        Returns:
            A minimal team page HTML.

        Raises:
            Nothing.
        """
        fetch_calls.append(url)
        team_id = url.rstrip("/").rsplit("/", 1)[-1]
        return _roster_html(["1", "2", "3", "90", "91"],
                            team_name=f"Team {team_id}")

    if fetch_page is None:
        fetch_page = real_fake_fetch

    def real_fake_robots():
        """Record a robots fetch and return an allow-all parser.

        Returns:
            An allow-all RobotFileParser.

        Raises:
            Nothing.
        """
        robot_calls.append(1)
        return _allow_robots()

    if robots is None:
        robots = real_fake_robots
    if overrides_path is None:
        overrides_path = tmp_path / "no_overrides.json"
    fixed_now = now or (
        lambda: datetime(2026, 12, 22, 0, 0, 0)
    )
    rc = rpd.run_pre_debut(
        output_dir=tmp_path,
        version="v1",
        cache_db=cache_db,
        fixtures_path=fixtures,
        overrides_path=overrides_path,
        ttl_hours=ttl_hours,
        max_fetches=max_fetches,
        delay=delay,
        offline=offline,
        split_enabled=split_enabled,
        now=fixed_now,
        fetch_page=fetch_page,
        robots=robots,
        sleep=sleeps.append,
    )
    return rc, fetch_calls, robot_calls, sleeps


def _read_artifact(tmp_path):
    """Read the written pre-debut artifact from tmp_path/v1.

    Args:
        tmp_path: The pytest tmp dir.

    Returns:
        The parsed artifact dict.

    Raises:
        OSError: If the artifact cannot be read.
    """
    path = tmp_path / "v1" / rpd.ARTIFACT_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def test_fetch_ttl_fresh_makes_no_http_and_no_robots(tmp_path):
    # A fresh cached page is used with zero HTTP requests and no robots
    # fetch.
    cache_db = tmp_path / "cache.sqlite3"
    url = scraper_teams.team_page_url("10")
    scraper_cache.set_cached_page(
        url, _roster_html(["1", "2", "3", "90", "91"]),
        db_path=cache_db,
    )
    rc, fetch_calls, robot_calls, sleeps = _run_driver(
        tmp_path,
        ["10"],
        cache_db=cache_db,
        fetch_page=lambda _url: pytest.fail("no HTTP expected"),
        robots=lambda: pytest.fail("no robots expected"),
    )
    assert rc == 0
    assert fetch_calls == []
    assert robot_calls == []
    assert sleeps == []
    entry = _read_artifact(tmp_path)["entries"][0]
    assert entry["page_id"] == "10"
    assert entry["decision"] == "keep"
    assert entry["retained"] == 3


def test_fetch_stale_page_refetches_after_robots(tmp_path):
    # A stale cached page is refetched after one robots fetch; delay is
    # slept before the page request (robots was the first request).
    cache_db = tmp_path / "cache.sqlite3"
    url = scraper_teams.team_page_url("10")
    scraper_cache.set_cached_page(
        url, _roster_html(["900", "901", "902", "903", "904"]),
        db_path=cache_db,
    )
    _set_fetched_at(cache_db, url, "2020-01-01T00:00:00+00:00")
    rc, fetch_calls, robot_calls, sleeps = _run_driver(
        tmp_path,
        ["10"],
        cache_db=cache_db,
        delay=1.5,
    )
    assert rc == 0
    assert fetch_calls == [url]
    assert robot_calls == [1]
    assert sleeps == [1.5]
    entry = _read_artifact(tmp_path)["entries"][0]
    assert entry["decision"] == "keep"
    assert entry["retained"] == 3


def test_fetch_max_fetches_cap_and_stale_fallback(tmp_path):
    # With max_fetches=1 only the first page is fetched; the second uses
    # its stale cached copy when present, else no_evidence.
    cache_db = tmp_path / "cache.sqlite3"
    url31 = scraper_teams.team_page_url("31")
    scraper_cache.set_cached_page(
        url31, _roster_html(["20", "21", "22", "23", "24"]),
        db_path=cache_db,
    )
    _set_fetched_at(cache_db, url31, "2020-01-01T00:00:00+00:00")
    rc, fetch_calls, _robots, _sleeps = _run_driver(
        tmp_path,
        ["30", "31"],
        cache_db=cache_db,
        max_fetches=1,
    )
    assert rc == 0
    assert fetch_calls == [scraper_teams.team_page_url("30")]
    entries = {e["page_id"]: e for e in _read_artifact(tmp_path)[
        "entries"
    ]}
    assert entries["31"]["decision"] == "debut"
    assert entries["31"]["roster"] == ["20", "21", "22", "23", "24"]
    # No cached copy over the cap -> no_evidence too.
    tmp2 = tmp_path / "nocache"
    tmp2.mkdir()
    rc2, fetch_calls2, _r2, _s2 = _run_driver(
        tmp2,
        ["30", "31"],
        cache_db=tmp2 / "cache.sqlite3",
        max_fetches=1,
    )
    assert rc2 == 0
    assert fetch_calls2 == [scraper_teams.team_page_url("30")]
    entries2 = {e["page_id"]: e for e in _read_artifact(tmp2)[
        "entries"
    ]}
    assert entries2["31"]["decision"] == "no_evidence"


def test_fetch_offline_makes_zero_calls(tmp_path):
    # --offline makes zero HTTP/robots calls and uses cached pages
    # regardless of TTL; a missing cached page is no_evidence.
    cache_db = tmp_path / "cache.sqlite3"
    url10 = scraper_teams.team_page_url("10")
    scraper_cache.set_cached_page(
        url10, _roster_html(["1", "2", "3", "90", "91"]),
        db_path=cache_db,
    )
    _set_fetched_at(cache_db, url10, "2020-01-01T00:00:00+00:00")
    rc, fetch_calls, robot_calls, _sleeps = _run_driver(
        tmp_path,
        ["10", "31"],
        cache_db=cache_db,
        offline=True,
        fetch_page=lambda _url: pytest.fail("no HTTP expected"),
        robots=lambda: pytest.fail("no robots expected"),
    )
    assert rc == 0
    assert fetch_calls == []
    assert robot_calls == []
    entries = {e["page_id"]: e for e in _read_artifact(tmp_path)[
        "entries"
    ]}
    assert entries["10"]["decision"] == "keep"
    assert entries["31"]["decision"] == "no_evidence"


def test_fetch_blocked_stops_and_writes_progress(tmp_path):
    # A VlrBlockedError on the second page stops all further requests,
    # writes the artifact with progress so far and exits 5.
    calls = []
    url30 = scraper_teams.team_page_url("30")
    url31 = scraper_teams.team_page_url("31")
    url32 = scraper_teams.team_page_url("32")

    def fake_fetch(url):
        """Return a roster for 30 and block on 31.

        Args:
            url: The requested team page URL.

        Returns:
            The HTML for url30.

        Raises:
            vlr.VlrBlockedError: For url31.
        """
        calls.append(url)
        if url == url31:
            raise vlr.VlrBlockedError("HTTP 429")
        return _roster_html(["1", "2", "3", "90", "91"])

    rc, _fetch, robot_calls, _sleeps = _run_driver(
        tmp_path, ["30", "31", "32"], fetch_page=fake_fetch
    )
    assert rc == 5
    assert calls == [url30, url31]
    assert url32 not in calls
    assert robot_calls == [1]
    entries = {e["page_id"]: e for e in _read_artifact(tmp_path)[
        "entries"
    ]}
    assert entries["30"]["decision"] == "continue"
    assert entries["31"]["decision"] == "no_evidence"
    assert entries["32"]["decision"] == "no_evidence"


def test_fetch_robots_failure_uses_cached_only_exit_zero(
    tmp_path, caplog
):
    # A robots.txt failure skips network work, uses cached pages only,
    # logs a WARNING and exits 0.
    cache_db = tmp_path / "cache.sqlite3"
    url10 = scraper_teams.team_page_url("10")
    scraper_cache.set_cached_page(
        url10, _roster_html(["1", "2", "3", "90", "91"]),
        db_path=cache_db,
    )
    _set_fetched_at(cache_db, url10, "2020-01-01T00:00:00+00:00")

    def bad_robots():
        """Raise a robots fetch error.

        Returns:
            Never returns.

        Raises:
            vlr.VlrFetchError: Always.
        """
        raise vlr.VlrFetchError("robots down")

    caplog.set_level(logging.WARNING)
    rc, fetch_calls, robot_calls, _sleeps = _run_driver(
        tmp_path,
        ["10", "31"],
        cache_db=cache_db,
        robots=bad_robots,
        fetch_page=lambda _url: pytest.fail("no page HTTP expected"),
    )
    assert rc == 0
    assert robot_calls == []
    assert fetch_calls == []
    entries = {e["page_id"]: e for e in _read_artifact(tmp_path)[
        "entries"
    ]}
    assert entries["10"]["decision"] == "keep"
    assert entries["31"]["decision"] == "no_evidence"
    assert "robots.txt" in caplog.text


def test_fetch_sleep_order_between_requests(tmp_path):
    # The delay is slept between every HTTP request and never before the
    # first: robots, then sleep, page A, sleep, page B.
    _write_dataset(tmp_path, "v1", BASE_MATCH_SPECS)
    _write_fixtures(tmp_path / "fixtures.json", ["30", "31"])
    events = []

    def fake_fetch(url):
        """Record a page request and return a roster page.

        Args:
            url: The requested team page URL.

        Returns:
            A minimal roster HTML string.

        Raises:
            Nothing.
        """
        events.append(("page", url))
        return _roster_html(["1", "2", "3", "90", "91"])

    def fake_robots():
        """Record a robots request and return an allow-all parser.

        Returns:
            An allow-all RobotFileParser.

        Raises:
            Nothing.
        """
        events.append(("robots", None))
        return _allow_robots()

    sleeps = []

    def fake_sleep(seconds):
        """Record a sleep event.

        Args:
            seconds: The slept duration.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        sleeps.append(seconds)
        events.append(("sleep", seconds))

    rc = rpd.run_pre_debut(
        output_dir=tmp_path,
        version="v1",
        cache_db=tmp_path / "cache.sqlite3",
        fixtures_path=tmp_path / "fixtures.json",
        overrides_path=tmp_path / "no_overrides.json",
        delay=1.5,
        now=lambda: datetime(2026, 12, 22),
        fetch_page=fake_fetch,
        robots=fake_robots,
        sleep=fake_sleep,
    )
    assert rc == 0
    assert sleeps == [1.5, 1.5]
    assert events == [
        ("robots", None),
        ("sleep", 1.5),
        ("page", scraper_teams.team_page_url("30")),
        ("sleep", 1.5),
        ("page", scraper_teams.team_page_url("31")),
    ]


def test_fetch_per_team_failure_is_no_evidence_exit_zero(
    tmp_path, caplog
):
    # A per-team fetch failure becomes no_evidence with a WARNING and
    # exits 0.
    def failing_fetch(url):
        """Raise a VlrFetchError for the page.

        Args:
            url: The requested URL.

        Returns:
            Never returns.

        Raises:
            vlr.VlrFetchError: Always.
        """
        raise vlr.VlrFetchError("network down")

    caplog.set_level(logging.WARNING)
    rc, _fetch, _robots, _sleeps = _run_driver(
        tmp_path, ["30"], fetch_page=failing_fetch
    )
    assert rc == 0
    entry = _read_artifact(tmp_path)["entries"][0]
    assert entry["decision"] == "no_evidence"
    assert "fetch failed" in caplog.text


def test_artifact_shape_counts_sorted_entries_and_names(tmp_path):
    # The D7 artifact shape, fixed --now timestamp, dataset max date,
    # counts per decision, sorted entries and fixture-scraped names.
    _write_dataset(tmp_path, "v1", BASE_MATCH_SPECS)
    fixtures = tmp_path / "fixtures.json"
    _write_fixtures(fixtures, ["30", "10"], names={"10": "Scraped 10"})
    rc, _fetch, _robots, _sleeps = _run_driver(
        tmp_path,
        None,
        fixtures_path=fixtures,
        now=lambda: datetime(2026, 12, 22, 1, 2, 3),
    )
    assert rc == 0
    artifact = _read_artifact(tmp_path)
    assert set(artifact) == {
        "schema_version", "dataset_version", "computed_at",
        "dataset_max_date", "split_enabled", "counts", "entries",
    }
    assert artifact["schema_version"] == 1
    assert artifact["dataset_version"] == "v1"
    assert artifact["computed_at"] == "2026-12-22T01:02:03"
    assert artifact["dataset_max_date"] == "2026-11-01T00:00:00"
    assert artifact["split_enabled"] is True
    assert set(artifact["counts"]) == set(rpd._DECISION_ORDER)
    assert sum(artifact["counts"].values()) == len(artifact["entries"])
    pages = [entry["page_id"] for entry in artifact["entries"]]
    assert pages == sorted(pages)
    entry = artifact["entries"][0]
    assert set(entry) == {
        "page_id", "team_name", "decision", "key",
        "matched_identity", "matched_page", "matched_team_name",
        "retained", "page_identity", "page_last_side", "roster",
        "roster_size", "roster_fetched_at", "source", "detail",
    }
    assert entry["page_id"] == "10"
    assert entry["team_name"] == "Scraped 10"
    assert entry["roster_size"] == 5
    assert entry["roster_fetched_at"] == "2026-12-22T01:02:03"


def test_missing_or_empty_fixtures_writes_zero_entries(tmp_path):
    # A missing, empty-list or blank fixtures file writes a zero-entry
    # artifact and exits 0.
    cases = (
        ("missing", None),
        ("empty", json.dumps({"fixtures": []})),
        ("blank", ""),
    )
    for name, content in cases:
        run_dir = tmp_path / name
        run_dir.mkdir()
        fixtures = run_dir / "fixtures.json"
        if content is not None:
            fixtures.write_text(content, encoding="utf-8")
        rc, fetch_calls, robot_calls, _sleeps = _run_driver(
            run_dir,
            None,
            fixtures_path=fixtures,
        )
        assert rc == 0
        assert fetch_calls == []
        assert robot_calls == []
        artifact = _read_artifact(run_dir)
        assert artifact["entries"] == []
        assert sum(artifact["counts"].values()) == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"schema_version": 2, "overrides": []},
        {"schema_version": 1, "overrides": {}},
        {"schema_version": 1, "overrides": [
            {"page_id": "abc", "action": "new", "reason": "x"}
        ]},
        {"schema_version": 1, "overrides": [
            {"page_id": "10", "action": "bogus", "reason": "x"}
        ]},
        {"schema_version": 1, "overrides": [
            {"page_id": "10", "action": "new", "reason": "  "}
        ]},
        {"schema_version": 1, "overrides": [
            {"page_id": "10", "action": "continue", "reason": "x"}
        ]},
        {"schema_version": 1, "overrides": [
            {"page_id": "10", "action": "new", "reason": "a"},
            {"page_id": "10", "action": "new", "reason": "b"},
        ]},
    ],
)
def test_invalid_overrides_exit_2_and_remove_existing_artifact(
    tmp_path, payload
):
    # A structurally invalid overrides file exits 2 and the driver has
    # already deleted any existing artifact.
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True)
    artifact_path = version_dir / rpd.ARTIFACT_FILENAME
    artifact_path.write_text("{}", encoding="utf-8")
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps(payload), encoding="utf-8")
    rc = rpd.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--cache-db", str(tmp_path / "cache.sqlite3"),
            "--fixtures", str(tmp_path / "fixtures.json"),
            "--overrides", str(overrides),
        ]
    )
    assert rc == 2
    assert not artifact_path.exists()


def test_unknown_scope_without_cache_db_exits_2(tmp_path):
    # An unknown configured scope with no --cache-db exits 2.
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True)
    artifact_path = version_dir / rpd.ARTIFACT_FILENAME
    artifact_path.write_text("{}", encoding="utf-8")
    rc = rpd.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--scope", "definitely-not-a-scope",
            "--fixtures", str(tmp_path / "fixtures.json"),
            "--overrides", str(tmp_path / "no_overrides.json"),
        ]
    )
    assert rc == 2
    assert not artifact_path.exists()


def test_parse_args_defaults_and_flags():
    # The CLI defaults match the plan and --no-split flips split_enabled.
    args = rpd.parse_args([])
    assert args.version == "v1"
    assert args.scope is None
    assert args.cache_db is None
    assert args.ttl_hours == 48.0
    assert args.max_fetches == 64
    assert args.delay == vlr.POLITE_DELAY_SECONDS
    assert args.offline is False
    assert args.no_split is False
    assert args.now is None
    args2 = rpd.parse_args(["--no-split", "--offline", "--delay", "0.5"])
    assert args2.no_split is True
    assert args2.offline is True
    assert args2.delay == pytest.approx(0.5)
