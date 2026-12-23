"""Tests for the tier-2 last-team coverage audit (M55b1 D7)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd

from drivers import audit_tier2_coverage as audit
from drivers import tier2_data
from utils.table_io import write_parquet


def _ts(text):
    """Parse a timestamp string for synthetic appearance tables.

    Args:
        text: ISO-8601 timestamp string.

    Returns:
        A :class:`pandas.Timestamp`.

    Raises:
        Nothing (parse errors propagate).
    """
    return pd.Timestamp(text)


def _appearance(player, team_id, team_name, match_id, date, source):
    """Build one synthetic appearance row dict.

    Args:
        player: Player id.
        team_id: Team id.
        team_name: Team display name.
        match_id: Match id.
        date: ISO timestamp string.
        source: ``league`` or ``tier2``.

    Returns:
        A dict with the appearance columns.

    Raises:
        Nothing.
    """
    return {
        "player_id": player,
        "team_id": team_id,
        "team_name": team_name,
        "match_id": match_id,
        "date": _ts(date),
        "source": source,
        "region": "emea",
    }


def _write_world(out_dir):
    """Write synthetic world matches and player stats tables.

    Args:
        out_dir: Parent output directory (``<out_dir>/world`` created).

    Returns:
        Nothing.

    Raises:
        Nothing (pandas/parquet errors propagate).
    """
    version_dir = out_dir / "world"
    matches = pd.DataFrame(
        [
            {
                "match_id": "L1a",
                "date": "2026-06-01T12:00:00",
                "team1_name": "Old",
                "team1_id": "1",
                "team2_name": "Other",
                "team2_id": "2",
                "region": "emea",
            },
            {
                "match_id": "L1b",
                "date": "2026-06-05T12:00:00",
                "team1_name": "Old",
                "team1_id": "1",
                "team2_name": "Other",
                "team2_id": "2",
                "region": "emea",
            },
            {
                "match_id": "L2",
                "date": "2026-08-10T12:00:00",
                "team1_name": "Debut",
                "team1_id": "10",
                "team2_name": "Old",
                "team2_id": "1",
                "region": "emea",
            },
        ]
    )
    pms_rows = [
        ("L1a", 0, "Old1", "old1", "Old"),
        ("L1a", 0, "Old1", "den2", "Old"),
        ("L1a", 0, "Other1", "other1", "Other"),
        ("L1a", 0, "Other1", "lx2", "Other"),
        ("L1b", 0, "Old1", "old2", "Old"),
        ("L1b", 0, "Other1", "den5", "Other"),
    ]
    for player in ("den1", "den2", "den3", "den4", "den5"):
        pms_rows.append(("L2", 0, player, player, "Debut"))
    pms_rows.append(("L2", 0, "Old1", "old1", "Old"))
    pms = pd.DataFrame(
        pms_rows,
        columns=[
            "match_id",
            "map_index",
            "player_name",
            "player_id",
            "team_name",
        ],
    )
    write_parquet(matches, version_dir / "matches.parquet")
    write_parquet(pms, version_dir / "player_map_stats.parquet")


def _tier2_config():
    """Build the fake config for the tier-2 compact build.

    Args:
        Nothing.

    Returns:
        A ``SimpleNamespace`` with one ``tier2`` scope event ``Tier
        Event`` (id 900).

    Raises:
        Nothing.
    """
    scope = SimpleNamespace(
        name="tier2",
        events=(
            SimpleNamespace(
                id=900,
                name="Tier Event",
                region="emea",
                url=(
                    "https://www.vlr.gg/event/matches/900/tier-event/"
                    "?series_id=all"
                ),
            ),
        ),
    )
    return SimpleNamespace(event_scopes={"tier2": scope})


def _build_tier2(out_dir):
    """Write synthetic materialised tier-2 tables and build compact.

    Args:
        out_dir: Parent output directory.

    Returns:
        Nothing.

    Raises:
        Nothing (build errors propagate).
    """
    version_dir = out_dir / "tier2"
    matches = pd.DataFrame(
        [
            _t2_match("T1", "2026-05-01T12:00:00", "500", "501"),
            _t2_match("T2", "2026-05-10T12:00:00", "500", "501"),
            _t2_match("T3", "2026-05-15T12:00:00", "500", "502"),
            _t2_match("T4", "2026-04-01T12:00:00", "10", "500"),
            _t2_match("T5", "2026-08-10T12:00:00", "500", "501"),
            _t2_match("T6", "2026-11-01T12:00:00", "501", "502"),
        ]
    )
    pms_rows = [
        ("T4", 0, "p10", "p10", "Debut", "10"),
        ("T4", 0, "t1p", "t1p", "TierTeam", "500"),
        ("T1", 0, "den1", "den1", "TierTeam", "500"),
        ("T1", 0, "den2", "den2", "TierTeam", "500"),
        ("T1", 0, "tbp", "tbp", "TierB", "501"),
        ("T2", 0, "den1", "den1", "TierTeam", "500"),
        ("T2", 0, "tbp", "tbp", "TierB", "501"),
        ("T3", 0, "den1", "den1", "TierTeam", "500"),
        ("T3", 0, "lxc", "lxc", "TierC", "502"),
        ("T5", 0, "den3", "den3", "TierTeam", "500"),
        ("T5", 0, "tbp", "tbp", "TierB", "501"),
        ("T6", 0, "lx2", "lx2", "TierB", "501"),
        ("T6", 0, "lxc", "lxc", "TierC", "502"),
    ]
    pms = pd.DataFrame(
        [
            {
                "match_id": match_id,
                "map_index": map_index,
                "player_name": name,
                "player_id": pid,
                "team_name": team_name,
            }
            for (
                match_id,
                map_index,
                name,
                pid,
                team_name,
                _team_id,
            ) in pms_rows
        ]
    )
    maps = pd.DataFrame(
        columns=[
            "match_id",
            "map_index",
            "map_name",
            "team1_score",
            "team2_score",
        ]
    )
    write_parquet(matches, version_dir / "matches.parquet")
    write_parquet(maps, version_dir / "maps.parquet")
    write_parquet(pms, version_dir / "player_map_stats.parquet")
    tier2_data.build_compact(
        out_dir, config=_tier2_config()
    )


def _t2_match(match_id, date, team1_id, team2_id):
    """Build one synthetic tier-2 matches row dict.

    Args:
        match_id: Match id.
        date: ISO timestamp string.
        team1_id: Side-1 team id.
        team2_id: Side-2 team id.

    Returns:
        A dict with the materialised matches-table columns.

    Raises:
        Nothing.
    """
    names = {
        "500": "TierTeam",
        "501": "TierB",
        "502": "TierC",
        "10": "Debut",
    }
    return {
        "match_id": match_id,
        "event_name": "Tier Event",
        "date": date,
        "team1_name": names[team1_id],
        "team1_id": team1_id,
        "team2_name": names[team2_id],
        "team2_id": team2_id,
        "team1_score": 2,
        "team2_score": 0,
        "best_of": "Bo3",
        "season": 2026,
        "series_stage": None,
    }


def _write_live(path, entries):
    """Write a synthetic live roster artifact JSON file.

    Args:
        path: Destination path.
        entries: List of entry dicts.

    Returns:
        The written path.

    Raises:
        Nothing.
    """
    path.write_text(
        json.dumps(
            {
                "computed_at": "2026-12-22T23:39:47",
                "entries": entries,
            }
        ),
        encoding="utf-8",
    )
    return path


def _default_live_entries():
    """Build the default synthetic live entries.

    Args:
        Nothing.

    Returns:
        A list of three entry dicts (debut, new, keep).

    Raises:
        Nothing.
    """
    return [
        {
            "page_id": "20",
            "team_name": "LiveDebut",
            "decision": "debut",
            "roster": ["den1", "lx1"],
        },
        {
            "page_id": "21",
            "team_name": "LiveNew",
            "decision": "new",
            "roster": ["den2", "lx2"],
        },
        {
            "page_id": "22",
            "team_name": "Kept",
            "decision": "keep",
            "roster": ["den1"],
        },
    ]


def _setup(tmp_path):
    """Build the full synthetic audit fixture.

    Args:
        tmp_path: pytest temporary directory.

    Returns:
        The parent output directory.

    Raises:
        Nothing (build errors propagate).
    """
    out_dir = tmp_path / "data"
    _write_world(out_dir)
    _build_tier2(out_dir)
    return out_dir


def _run_audit(tmp_path, out_dir, live_path=None, extra=()):
    """Run the audit CLI against the synthetic fixture.

    Args:
        tmp_path: pytest temporary directory.
        out_dir: The parent output directory.
        live_path: Optional live roster artifact path.
        extra: Extra CLI arguments.

    Returns:
        A tuple ``(exit_code, parsed_json_or_None)``.

    Raises:
        Nothing (file errors propagate).
    """
    out_path = tmp_path / "coverage.json"
    argv = [
        "--tier2-dir",
        str(out_dir / "tier2"),
        "--league-version",
        "world",
        "--output-dir",
        str(out_dir),
        "--out",
        str(out_path),
        *extra,
    ]
    if live_path is not None:
        argv += ["--live-rosters", str(live_path)]
    code = audit.main(argv)
    data = None
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
    return code, data


# last_appearances uses strict < and breaks date ties by match_id.
def test_last_appearances_strict_cutoff_and_tie():
    appearances = pd.DataFrame(
        [
            _appearance("p1", "A", "TeamA", "m1", "2026-01-01", "league"),
            _appearance("p1", "B", "TeamB", "m2", "2026-01-01", "league"),
            _appearance("p1", "C", "TeamC", "m3", "2026-02-01", "league"),
        ]
    )
    strict = audit.last_appearances(
        appearances, ["p1", "p2"], _ts("2026-02-01")
    )
    assert strict["p1"]["match_id"] == "m2"
    assert strict["p1"]["team_id"] == "B"
    assert strict["p2"] is None
    after = audit.last_appearances(
        appearances, ["p1"], _ts("2026-02-02")
    )
    assert after["p1"]["match_id"] == "m3"
    empty = audit.last_appearances(
        pd.DataFrame(columns=list(audit.APPEARANCE_COLUMNS)),
        ["p1"],
        _ts("2026-02-02"),
    )
    assert empty == {"p1": None}


# The most recent appearance wins across league and tier-2 sources.
def test_last_appearances_source_by_recency():
    appearances = pd.DataFrame(
        [
            _appearance("p1", "500", "T2", "t1", "2026-03-01", "tier2"),
            _appearance("p1", "1", "L", "l1", "2026-02-01", "league"),
            _appearance("p2", "1", "L", "l2", "2026-03-01", "league"),
            _appearance("p2", "500", "T2", "t2", "2026-02-01", "tier2"),
        ]
    )
    result = audit.last_appearances(
        appearances, ["p1", "p2"], _ts("2026-04-01")
    )
    assert result["p1"]["source"] == "tier2"
    assert result["p1"]["team_id"] == "500"
    assert result["p2"]["source"] == "league"
    assert result["p2"]["team_id"] == "1"


# The backtest set is teams debuting on or after --debut-after.
def test_backtest_detection_and_cutoff(tmp_path):
    out_dir = _setup(tmp_path)
    code, data = _run_audit(tmp_path, out_dir)
    assert code == 0
    assert [team["team_id"] for team in data["backtest"]] == ["10"]
    team = data["backtest"][0]
    assert team["team_name"] == "Debut"
    assert team["before"] == "2026-08-10T12:00:00"
    assert team["starters"] == [
        "den1", "den2", "den3", "den4", "den5",
    ]
    later_code, later = _run_audit(
        tmp_path, out_dir, extra=["--debut-after", "2026-08-11"]
    )
    assert later_code == 0
    assert later["backtest"] == []
    assert later["overall"]["backtest"]["teams"] == 0
    assert later["overall"]["backtest"]["pct_any_last_team"] == 0.0


# The per-team report has source counts, last tier-2 teams and own page.
def test_team_report_counts_and_tier2_teams(tmp_path):
    out_dir = _setup(tmp_path)
    code, data = _run_audit(tmp_path, out_dir)
    assert code == 0
    team = data["backtest"][0]
    assert team["source_counts"] == {
        "league": 2,
        "tier2": 1,
        "none": 2,
    }
    assert team["last_tier2_teams"] == [
        {
            "team_id": "500",
            "team_name": "TierTeam",
            "starters": 1,
            "matches_before": 4,
        }
    ]
    assert team["own_page_tier2_matches"] == 1
    detail = {row["player_id"]: row for row in team["starters_detail"]}
    assert detail["den1"]["source"] == "tier2"
    assert detail["den1"]["last_team_matches"] == 3
    assert detail["den2"]["source"] == "league"
    assert detail["den2"]["team_id"] == "1"
    assert detail["den3"]["source"] == "none"
    assert detail["den5"]["source"] == "league"
    assert detail["den5"]["team_id"] == "2"


# Overall percentages match the backtest and live starter counts.
def test_overall_percentages_and_output_shape(tmp_path):
    out_dir = _setup(tmp_path)
    live_path = _write_live(
        tmp_path / "live.json", _default_live_entries()
    )
    code, data = _run_audit(
        tmp_path, out_dir, live_path=live_path
    )
    assert code == 0
    assert data["schema_version"] == 1
    assert set(data) == {
        "schema_version",
        "generated_at",
        "debut_after",
        "overall",
        "backtest",
        "live",
    }
    assert data["debut_after"] == "2026-07-01T00:00:00"
    assert data["overall"]["backtest"] == {
        "teams": 1,
        "starters": 5,
        "with_any_last_team": 3,
        "pct_any_last_team": 60.0,
        "with_league_last_team": 2,
        "with_tier2_last_team": 1,
        "pct_tier2_last_team": 20.0,
    }
    assert data["overall"]["live"] == {
        "teams": 2,
        "starters": 4,
        "with_any_last_team": 3,
        "pct_any_last_team": 75.0,
        "with_league_last_team": 2,
        "with_tier2_last_team": 1,
        "pct_tier2_last_team": 25.0,
    }


# Live entries are filtered to decision debut/new and use computed_at.
def test_live_decision_filter_and_before(tmp_path):
    out_dir = _setup(tmp_path)
    live_path = _write_live(
        tmp_path / "live.json", _default_live_entries()
    )
    code, data = _run_audit(
        tmp_path, out_dir, live_path=live_path
    )
    assert code == 0
    assert [team["team_id"] for team in data["live"]] == ["20", "21"]
    assert [team["decision"] for team in data["live"]] == [
        "debut",
        "new",
    ]
    for team in data["live"]:
        assert team["before"] == "2026-12-22T23:39:47"
    live_debut = data["live"][0]
    assert live_debut["source_counts"] == {
        "league": 1,
        "tier2": 0,
        "none": 1,
    }
    live_new = data["live"][1]
    assert live_new["source_counts"] == {
        "league": 1,
        "tier2": 1,
        "none": 0,
    }
    assert live_new["last_tier2_teams"] == [
        {
            "team_id": "501",
            "team_name": "TierB",
            "starters": 1,
            "matches_before": 4,
        }
    ]
    keep_only = _write_live(
        tmp_path / "keep.json",
        [
            {
                "page_id": "22",
                "team_name": "Kept",
                "decision": "keep",
                "roster": ["den1"],
            }
        ],
    )
    code2, data2 = _run_audit(
        tmp_path, out_dir, live_path=keep_only
    )
    assert code2 == 0
    assert data2["live"] == []
    assert data2["overall"]["live"] is None


# Unreadable inputs exit 2 without writing the output file.
def test_unreadable_inputs_exit_2(tmp_path):
    out_dir = _setup(tmp_path)
    out_path = tmp_path / "bad.json"
    code = audit.main(
        [
            "--tier2-dir",
            str(tmp_path / "missing"),
            "--league-version",
            "world",
            "--output-dir",
            str(out_dir),
            "--out",
            str(out_path),
        ]
    )
    assert code == 2
    assert not out_path.exists()
    bad_live = tmp_path / "broken.json"
    bad_live.write_text("{not json", encoding="utf-8")
    code2 = audit.main(
        [
            "--tier2-dir",
            str(out_dir / "tier2"),
            "--league-version",
            "world",
            "--output-dir",
            str(out_dir),
            "--live-rosters",
            str(bad_live),
            "--out",
            str(out_path),
        ]
    )
    assert code2 == 2
    assert not out_path.exists()


# Appearance builders tag sources and dedupe per player/match/team.
def test_appearance_builders(tmp_path):
    out_dir = _setup(tmp_path)
    matches = pd.read_parquet(out_dir / "world" / "matches.parquet")
    pms = pd.read_parquet(
        out_dir / "world" / "player_map_stats.parquet"
    )
    league = audit.league_appearances(matches, pms)
    assert list(league.columns) == list(audit.APPEARANCE_COLUMNS)
    assert set(league["source"]) == {"league"}
    assert len(league) == len(
        league.drop_duplicates(
            subset=["player_id", "match_id", "team_id"]
        )
    )
    compact = tier2_data.load_tier2_compact(out_dir / "tier2")
    tier2 = audit.tier2_appearances(compact)
    assert list(tier2.columns) == list(audit.APPEARANCE_COLUMNS)
    assert set(tier2["source"]) == {"tier2"}
    den1 = tier2[tier2["player_id"] == "den1"]
    assert set(den1["team_id"]) == {"500"}
    assert len(den1) == 3
