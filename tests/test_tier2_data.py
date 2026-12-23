"""Tests for the compact tier-2 artifact builder and loader (M55b1)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from drivers import tier2_data
from drivers.tier2_data import (
    Tier2ArtifactError,
    build_compact,
    load_tier2_compact,
)
from utils.table_io import write_parquet

REPO_ROOT = Path(__file__).resolve().parent.parent


def _scope_event(event_id, name, region):
    """Build one fake tier2 scope event.

    Args:
        event_id: Positive integer vlr.gg event id.
        name: Event name.
        region: Scope region string.

    Returns:
        A ``SimpleNamespace`` with the ScopeEvent fields.

    Raises:
        Nothing.
    """
    return SimpleNamespace(
        id=event_id,
        name=name,
        region=region,
        url=(
            f"https://www.vlr.gg/event/matches/{event_id}/slug/"
            "?series_id=all"
        ),
    )


def _config():
    """Build a fake config with the two-event ``tier2`` scope.

    Args:
        Nothing.

    Returns:
        A ``SimpleNamespace`` carrying ``event_scopes['tier2']``.

    Raises:
        Nothing.
    """
    scope = SimpleNamespace(
        name="tier2",
        events=(
            _scope_event(100, "Event One", "emea"),
            _scope_event(101, "Event Two", "pacific"),
        ),
    )
    return SimpleNamespace(event_scopes={"tier2": scope})


def _write_materialised(out_dir: Path) -> Path:
    """Write synthetic materialised tier-2 tables under ``out_dir``.

    Args:
        out_dir: The parent data directory (``<out_dir>/tier2`` is
            created).

    Returns:
        The ``out_dir`` path.

    Raises:
        Nothing (pandas/parquet errors would propagate).
    """
    version_dir = out_dir / "tier2"
    matches = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "event_name": "Event One",
                "date": "2026-06-02T10:00:00",
                "team1_name": "Alpha",
                "team1_id": "1",
                "team2_name": "Beta",
                "team2_id": "2",
                "team1_score": 2,
                "team2_score": 1,
                "best_of": "Bo3",
                "season": 2026,
                "series_stage": "Group Stage",
            },
            {
                "match_id": "m2",
                "event_name": "Event One",
                "date": "2026-06-01T10:00:00",
                "team1_name": "Gamma",
                "team1_id": "3",
                "team2_name": "Delta",
                "team2_id": "4",
                "team1_score": 1,
                "team2_score": 2,
                "best_of": "Bo3",
                "season": 2026,
                "series_stage": None,
            },
            {
                "match_id": "m3",
                "event_name": "Event Two",
                "date": "2026-06-03T10:00:00",
                "team1_name": "Alpha",
                "team1_id": "1",
                "team2_name": "Gamma",
                "team2_id": "3",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "season": None,
                "series_stage": "Playoffs: Final",
            },
            {
                "match_id": "m_missing",
                "event_name": "Event One",
                "date": "2026-06-04T10:00:00",
                "team1_name": "NoId",
                "team1_id": None,
                "team2_name": "Beta",
                "team2_id": "2",
                "team1_score": 0,
                "team2_score": 2,
                "best_of": "Bo3",
                "season": 2026,
                "series_stage": None,
            },
            {
                "match_id": "m_same",
                "event_name": "Event One",
                "date": "2026-06-05T10:00:00",
                "team1_name": "Same",
                "team1_id": "5",
                "team2_name": "Same",
                "team2_id": "6",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
                "season": 2026,
                "series_stage": None,
            },
        ]
    )
    matches["season"] = matches["season"].astype("Int64")
    maps = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "map_index": 0,
                "map_name": "Mirage",
                "team1_score": 13,
                "team2_score": 10,
            },
            {
                "match_id": "m1",
                "map_index": 1,
                "map_name": "Inferno",
                "team1_score": 10,
                "team2_score": 13,
            },
            {
                "match_id": "m2",
                "map_index": 0,
                "map_name": "Ascent",
                "team1_score": 13,
                "team2_score": 5,
            },
            {
                "match_id": "m3",
                "map_index": 0,
                "map_name": "Lotus",
                "team1_score": 13,
                "team2_score": 7,
            },
            {
                "match_id": "m_missing",
                "map_index": 0,
                "map_name": "Bind",
                "team1_score": 4,
                "team2_score": 13,
            },
        ]
    )
    pms = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "map_index": 0,
                "player_name": "P1",
                "player_id": "p1",
                "team_name": "Alpha",
            },
            {
                "match_id": "m1",
                "map_index": 0,
                "player_name": "P2",
                "player_id": "p2",
                "team_name": "Alpha",
            },
            {
                "match_id": "m1",
                "map_index": 0,
                "player_name": "P3",
                "player_id": "p3",
                "team_name": "Beta",
            },
            {
                "match_id": "m1",
                "map_index": 0,
                "player_name": "P4",
                "player_id": "p4",
                "team_name": "Beta",
            },
            {
                "match_id": "m1",
                "map_index": 1,
                "player_name": "P1",
                "player_id": "p1",
                "team_name": "Alpha",
            },
            {
                "match_id": "m1",
                "map_index": 1,
                "player_name": "P2",
                "player_id": "p2",
                "team_name": "Alpha",
            },
            {
                "match_id": "m1",
                "map_index": 1,
                "player_name": "P3",
                "player_id": "p3",
                "team_name": "Beta",
            },
            {
                "match_id": "m1",
                "map_index": 1,
                "player_name": "P4",
                "player_id": "p4",
                "team_name": "Beta",
            },
            {
                "match_id": "m2",
                "map_index": 0,
                "player_name": "P5",
                "player_id": "p5",
                "team_name": "Gamma",
            },
            {
                "match_id": "m2",
                "map_index": 0,
                "player_name": "P6",
                "player_id": "p6",
                "team_name": "Delta",
            },
            {
                "match_id": "m3",
                "map_index": 0,
                "player_name": "P1",
                "player_id": "p1",
                "team_name": "Alpha",
            },
            {
                "match_id": "m3",
                "map_index": 0,
                "player_name": "P5",
                "player_id": "p5",
                "team_name": "Gamma",
            },
            {
                "match_id": "m3",
                "map_index": 1,
                "player_name": "Ghost",
                "player_id": "p9",
                "team_name": "Unknown",
            },
            {
                "match_id": "m3",
                "map_index": 0,
                "player_name": "NoId",
                "player_id": None,
                "team_name": "Alpha",
            },
            {
                "match_id": "m_same",
                "map_index": 0,
                "player_name": "P7",
                "player_id": "p7",
                "team_name": "Same",
            },
            {
                "match_id": "m_missing",
                "map_index": 0,
                "player_name": "P8",
                "player_id": "p8",
                "team_name": "Beta",
            },
        ]
    )
    write_parquet(matches, version_dir / "matches.parquet")
    write_parquet(maps, version_dir / "maps.parquet")
    write_parquet(pms, version_dir / "player_map_stats.parquet")
    return out_dir


def _build(tmp_path, monkeypatch, config=None):
    """Write synthetic tables and build the compact artifact.

    Args:
        tmp_path: pytest temporary directory.
        monkeypatch: pytest monkeypatch fixture.
        config: Optional config object (defaults to ``_config()``).

    Returns:
        A tuple ``(out_dir, manifest)``.

    Raises:
        Nothing (build errors propagate).
    """
    out_dir = _write_materialised(tmp_path / "data")
    monkeypatch.setattr(
        tier2_data,
        "_utcnow",
        lambda: datetime(
            2026, 12, 22, 1, 2, 3, tzinfo=timezone.utc  # noqa: UP017
        ),
    )
    manifest = build_compact(out_dir, config=config or _config())
    return out_dir, manifest


# Compact matches keep both-team-id rows, sorted by date then match_id.
def test_build_matches_columns_dtypes_and_sort(tmp_path, monkeypatch):
    out_dir, manifest = _build(tmp_path, monkeypatch)
    compact = load_tier2_compact(out_dir / "tier2")
    matches = compact.matches
    assert list(matches.columns) == list(
        tier2_data.MATCHES_OUT_COLUMNS
    )
    assert list(matches["match_id"]) == [
        "m2", "m1", "m3", "m_same",
    ]
    assert str(matches["season"].dtype) == "Int64"
    assert str(matches["team1_score"].dtype) == "Int64"
    assert str(matches["team2_score"].dtype) == "Int64"
    assert str(matches["event_id"].dtype) == "int64"
    assert matches.loc[matches["match_id"] == "m3", "event_id"].iloc[
        0
    ] == 101
    assert matches.loc[matches["match_id"] == "m3", "region"].iloc[
        0
    ] == "pacific"
    assert matches.loc[matches["match_id"] == "m3", "season"].iloc[
        0
    ] is pd.NA
    assert manifest["counts"]["dropped_missing_team_id"] == 1


# Maps keep only kept match ids and are sorted by match, map index.
def test_build_maps_only_kept_and_sorted(tmp_path, monkeypatch):
    out_dir, _ = _build(tmp_path, monkeypatch)
    compact = load_tier2_compact(out_dir / "tier2")
    maps = compact.maps
    assert list(maps.columns) == list(tier2_data.MAPS_OUT_COLUMNS)
    assert "m_missing" not in set(maps["match_id"])
    pairs = list(zip(maps["match_id"], maps["map_index"]))
    assert pairs == [
        ("m1", 0),
        ("m1", 1),
        ("m2", 0),
        ("m3", 0),
    ]
    assert str(maps["map_index"].dtype) == "Int64"
    assert str(maps["team1_score"].dtype) == "Int64"


# Rosters count maps played and flag the first-map side roster.
def test_build_rosters_maps_played_and_first_map(
    tmp_path, monkeypatch
):
    out_dir, manifest = _build(tmp_path, monkeypatch)
    compact = load_tier2_compact(out_dir / "tier2")
    rosters = compact.rosters
    assert list(rosters.columns) == list(
        tier2_data.ROSTERS_OUT_COLUMNS
    )
    assert str(rosters["maps_played"].dtype) == "Int64"
    assert str(rosters["on_first_map"].dtype) == "bool"
    m1 = rosters[rosters["match_id"] == "m1"]
    assert list(zip(m1["team_id"], m1["player_id"])) == [
        ("1", "p1"),
        ("1", "p2"),
        ("2", "p3"),
        ("2", "p4"),
    ]
    assert list(m1["maps_played"]) == [2, 2, 2, 2]
    assert list(m1["on_first_map"]) == [True, True, True, True]
    m3 = rosters[rosters["match_id"] == "m3"]
    assert list(zip(m3["team_id"], m3["player_id"])) == [
        ("1", "p1"),
        ("3", "p5"),
    ]
    assert list(m3["maps_played"]) == [1, 1]
    assert manifest["counts"]["dropped_roster_rows"] == 2
    assert manifest["counts"]["dropped_null_player_id"] == 1
    assert "p9" not in set(rosters["player_id"])
    assert "p7" not in set(rosters["player_id"])
    assert "p8" not in set(rosters["player_id"])


# The manifest records counts, window, events, file hashes and sizes.
def test_manifest_counts_window_events_files(
    tmp_path, monkeypatch
):
    out_dir, manifest = _build(tmp_path, monkeypatch)
    assert manifest["schema_version"] == 1
    assert manifest["scope"] == "tier2"
    assert manifest["built_at"] == "2026-12-22T01:02:03"
    assert manifest["window"] == {
        "min_date": "2026-06-01T10:00:00",
        "max_date": "2026-06-05T10:00:00",
    }
    assert manifest["counts"] == {
        "events": 2,
        "matches": 4,
        "maps": 4,
        "roster_rows": 8,
        "teams": 6,
        "players": 6,
        "dropped_missing_team_id": 1,
        "dropped_roster_rows": 2,
        "dropped_null_player_id": 1,
    }
    assert manifest["events"] == [
        {
            "id": 100,
            "name": "Event One",
            "region": "emea",
            "matches": 3,
            "first_date": "2026-06-01T10:00:00",
            "last_date": "2026-06-05T10:00:00",
        },
        {
            "id": 101,
            "name": "Event Two",
            "region": "pacific",
            "matches": 1,
            "first_date": "2026-06-03T10:00:00",
            "last_date": "2026-06-03T10:00:00",
        },
    ]
    assert manifest["scrape"] is None
    assert set(manifest["files"]) == {
        "tier2_matches.parquet",
        "tier2_maps.parquet",
        "tier2_rosters.parquet",
    }
    for filename, info in manifest["files"].items():
        path = out_dir / "tier2" / filename
        assert info["bytes"] == path.stat().st_size
        assert len(info["sha256"]) == 64
    assert manifest["files"]["tier2_matches.parquet"]["rows"] == 4
    written = json.loads(
        (out_dir / "tier2" / "tier2_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert written == manifest


# The scrape block copies state + totals when a progress file exists.
def test_manifest_scrape_block_from_progress(tmp_path, monkeypatch):
    out_dir = _write_materialised(tmp_path / "data")
    progress = out_dir / "tier2" / "scrape_progress.json"
    progress.write_text(
        json.dumps({"state": "complete", "totals": {"listed": 4}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        tier2_data,
        "_utcnow",
        lambda: datetime(
            2026,
            12,
            22,
            tzinfo=timezone.utc,  # noqa: UP017
        ),
    )
    manifest = build_compact(out_dir, config=_config())
    assert manifest["scrape"] == {
        "state": "complete",
        "listed": 4,
    }


# Building twice gives byte-identical parquet files.
def test_rebuild_is_byte_identical(tmp_path, monkeypatch):
    out_dir, first = _build(tmp_path, monkeypatch)
    parquet_dir = out_dir / "tier2"
    names = (
        "tier2_matches.parquet",
        "tier2_maps.parquet",
        "tier2_rosters.parquet",
    )
    before = {name: (parquet_dir / name).read_bytes() for name in names}
    monkeypatch.setattr(
        tier2_data,
        "_utcnow",
        lambda: datetime(
            2026,
            12,
            23,
            tzinfo=timezone.utc,  # noqa: UP017
        ),
    )
    second = build_compact(out_dir, config=_config())
    for name in names:
        assert (parquet_dir / name).read_bytes() == before[name]
    assert second["built_at"] != first["built_at"]
    assert second["files"] == first["files"]


# Loader rejects a manifest hash mismatch.
def test_loader_rejects_wrong_sha(tmp_path, monkeypatch):
    out_dir, _ = _build(tmp_path, monkeypatch)
    manifest_path = out_dir / "tier2" / "tier2_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["tier2_matches.parquet"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(Tier2ArtifactError, match="sha256"):
        load_tier2_compact(out_dir / "tier2")


# Loader rejects a required column that is missing.
def test_loader_rejects_missing_column(tmp_path, monkeypatch):
    out_dir, _ = _build(tmp_path, monkeypatch)
    tier2_dir = out_dir / "tier2"
    matches = pd.read_parquet(tier2_dir / "tier2_matches.parquet")
    matches = matches.drop(columns=["region"])
    write_parquet(matches, tier2_dir / "tier2_matches.parquet")
    manifest_path = tier2_dir / "tier2_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data = (tier2_dir / "tier2_matches.parquet").read_bytes()
    manifest["files"]["tier2_matches.parquet"] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "rows": len(matches),
        "bytes": len(data),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(Tier2ArtifactError, match="missing required"):
        load_tier2_compact(tier2_dir)


# Loader rejects a wrong manifest schema_version.
def test_loader_rejects_wrong_schema_version(tmp_path, monkeypatch):
    out_dir, _ = _build(tmp_path, monkeypatch)
    manifest_path = out_dir / "tier2" / "tier2_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(Tier2ArtifactError, match="schema_version"):
        load_tier2_compact(out_dir / "tier2")


def _rewrite_with_manifest(tmp_path, monkeypatch, filename, mutate):
    """Rewrite one artifact parquet and refresh its manifest entry.

    Args:
        tmp_path: pytest temporary directory.
        monkeypatch: pytest monkeypatch fixture.
        filename: The artifact parquet file name to mutate.
        mutate: Callable taking a DataFrame and returning the new one.

    Returns:
        The tier-2 artifact directory.

    Raises:
        Nothing (I/O errors propagate).
    """
    out_dir, _ = _build(tmp_path, monkeypatch)
    tier2_dir = out_dir / "tier2"
    frame = mutate(pd.read_parquet(tier2_dir / filename))
    write_parquet(frame, tier2_dir / filename)
    manifest_path = tier2_dir / "tier2_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data = (tier2_dir / filename).read_bytes()
    manifest["files"][filename] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "rows": len(frame),
        "bytes": len(data),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return tier2_dir


# Loader rejects orphan map rows.
def test_loader_rejects_orphan_map_rows(tmp_path, monkeypatch):
    def add_orphan(frame):
        """Append a map row for an unknown match id."""
        extra = frame.iloc[[0]].copy()
        extra["match_id"] = "unknown"
        return pd.concat([frame, extra], ignore_index=True)

    tier2_dir = _rewrite_with_manifest(
        tmp_path, monkeypatch, "tier2_maps.parquet", add_orphan
    )
    with pytest.raises(Tier2ArtifactError, match="orphan match_id"):
        load_tier2_compact(tier2_dir)


# Loader rejects orphan roster rows.
def test_loader_rejects_orphan_roster_rows(tmp_path, monkeypatch):
    def add_orphan(frame):
        """Append a roster row for an unknown match id."""
        extra = frame.iloc[[0]].copy()
        extra["match_id"] = "unknown"
        return pd.concat([frame, extra], ignore_index=True)

    tier2_dir = _rewrite_with_manifest(
        tmp_path, monkeypatch, "tier2_rosters.parquet", add_orphan
    )
    with pytest.raises(Tier2ArtifactError, match="orphan match_id"):
        load_tier2_compact(tier2_dir)


# A missing manifest propagates FileNotFoundError.
def test_loader_missing_manifest_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_tier2_compact(tmp_path)


# verify exits 0 ok, 2 invalid, 1 missing.
def test_verify_exit_codes(tmp_path, monkeypatch):
    out_dir, _ = _build(tmp_path, monkeypatch)
    ok = tier2_data.main(
        ["verify", "--output-dir", str(out_dir)]
    )
    assert ok == 0
    missing = tier2_data.main(
        ["verify", "--output-dir", str(tmp_path / "empty")]
    )
    assert missing == 1
    manifest_path = out_dir / "tier2" / "tier2_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 3
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    invalid = tier2_data.main(
        ["verify", "--output-dir", str(out_dir)]
    )
    assert invalid == 2


# build CLI exits 0 on success and 1 on missing input tables.
def test_build_cli_exit_codes(tmp_path, monkeypatch):
    out_dir = _write_materialised(tmp_path / "data")
    code = tier2_data.main(
        ["build", "--output-dir", str(out_dir)], config=_config()
    )
    assert code == 0
    assert (out_dir / "tier2" / "tier2_manifest.json").exists()
    missing = tier2_data.main(
        ["build", "--output-dir", str(tmp_path / "none")],
        config=_config(),
    )
    assert missing == 1


# The build size gate rejects artifacts over 2 MB.
def test_build_size_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(tier2_data, "MAX_ARTIFACT_BYTES", 10)
    out_dir = _write_materialised(tmp_path / "data")
    with pytest.raises(Tier2ArtifactError, match="size gate"):
        build_compact(out_dir, config=_config())


# Event names outside the configured scope raise Tier2ArtifactError.
def test_build_rejects_unknown_event_name(tmp_path, monkeypatch):
    out_dir = _write_materialised(tmp_path / "data")
    scope = SimpleNamespace(
        name="tier2",
        events=(_scope_event(100, "Other Event", "emea"),),
    )
    cfg = SimpleNamespace(event_scopes={"tier2": scope})
    with pytest.raises(Tier2ArtifactError, match="outside the tier2"):
        build_compact(out_dir, config=cfg)


# The four compact artifact files are trackable; siblings stay ignored.
def test_tier2_compact_files_not_gitignored():
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if inside.returncode != 0:
        pytest.skip("not inside a git work tree")
    not_ignored = (
        "data/tier2/tier2_matches.parquet",
        "data/tier2/tier2_maps.parquet",
        "data/tier2/tier2_rosters.parquet",
        "data/tier2/tier2_manifest.json",
    )
    for path in not_ignored:
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", path],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 1, path
    ignored = (
        "data/tier2/matches.parquet",
        "data/tier2/maps.parquet",
        "data/tier2/player_map_stats.parquet",
        "data/tier2/report.json",
        "data/tier2/scrape_progress.json",
    )
    for path in ignored:
        result = subprocess.run(
            ["git", "check-ignore", path],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, path


# The committed tier-2 compact artifact loads, validates, covers all four
# regions, and contains the 2026 Stage 2 debut teams (except Fluxo W7M
# 23141, which played no tier-2 event in the window; see report.md).
def test_real_tier2_compact_artifact():
    compact = load_tier2_compact(REPO_ROOT / "data" / "tier2")
    assert compact.manifest["scope"] == "tier2"
    assert len(compact.matches) >= 1000
    assert set(compact.matches["region"]) == {
        "emea",
        "americas",
        "pacific",
        "china",
    }
    teams = set(compact.matches["team1_id"]) | set(
        compact.matches["team2_id"]
    )
    backtest_ids = {
        "20603",
        "12784",
        "14478",
        "11232",
        "20085",
        "876",
        "19189",
        "623",
        "18299",
        "17167",
        "22142",
        "11001",
        "15072",
        "23141",
    }
    assert backtest_ids - teams == {"23141"}
    assert (backtest_ids - {"23141"}) <= teams
