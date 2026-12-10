"""Tests for derive_map_pools (roadmap M43c D4).

All tests run against a synthetic tmp output dir (never the real
``data/``): small matches/veto_actions Parquet files are written via
pandas, then the module's pure helpers and ``main`` are exercised.
No live network, no real cache/data directories.
"""

import json

import pandas as pd

from drivers import derive_map_pools

POOL_A = ["Abyss", "Ascent", "Haven", "Lotus", "Split", "Summit", "Sunset"]
POOL_B = ["Bind", "Ascent", "Haven", "Lotus", "Split", "Summit", "Sunset"]


def _write_tables(tmp_path, version="v1", matches=(), vetoes=()):
    """Write synthetic matches/veto_actions Parquet tables.

    Args:
        tmp_path: The temp directory to write under.
        version: The version subdirectory name.
        matches: Iterable of ``(match_id, date_str)`` tuples.
        vetoes: Iterable of ``(match_id, map_name)`` tuples.

    Returns:
        The version directory path.

    Raises:
        Nothing.
    """
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    matches_df = pd.DataFrame(
        list(matches), columns=["match_id", "date"]
    )
    veto_df = pd.DataFrame(list(vetoes), columns=["match_id", "map_name"])
    matches_df.to_parquet(version_dir / "matches.parquet", index=False)
    veto_df.to_parquet(version_dir / "veto_actions.parquet", index=False)
    return version_dir


def _veto_rows(match_id, pool):
    """Build the veto rows naming a complete pool for one match.

    Args:
        match_id: The match id to attach the rows to.
        pool: Iterable of the 7 pool map names.

    Returns:
        A list of ``(match_id, map_name)`` tuples, one per pool map.

    Raises:
        Nothing.
    """
    return [(match_id, name) for name in pool]


def test_build_match_pools_two_runs(tmp_path):
    # Two pools across dates give two runs with the right bounds and
    # counts: A on 2026-04-01/02, B on 2026-05-10.
    version_dir = _write_tables(
        tmp_path,
        matches=[
            ("m1", "2026-04-01T00:00:00"),
            ("m2", "2026-04-02T00:00:00"),
            ("m3", "2026-05-10T00:00:00"),
        ],
        vetoes=(
            _veto_rows("m1", POOL_A)
            + _veto_rows("m2", POOL_A)
            + _veto_rows("m3", POOL_B)
        ),
    )
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    veto_df = pd.read_parquet(version_dir / "veto_actions.parquet")
    entries, flags = derive_map_pools.build_match_pools(matches_df, veto_df)
    runs, flip_flags = derive_map_pools.group_runs(entries)
    assert flags == []
    assert flip_flags == []
    assert len(runs) == 2
    assert runs[0]["pool"] == sorted(POOL_A)
    assert runs[0]["first_date"] == "2026-04-01T00:00:00"
    assert runs[0]["last_date"] == "2026-04-02T00:00:00"
    assert runs[0]["n_matches"] == 2
    assert runs[0]["match_ids_head"] == ["m1", "m2"]
    assert runs[1]["pool"] == sorted(POOL_B)
    assert runs[1]["n_matches"] == 1


def test_build_match_pools_incomplete_flagged_and_excluded(tmp_path):
    # A match with a 6-map veto (and one with no veto rows) is flagged
    # and excluded from the runs, while the complete match still forms
    # its own run.
    version_dir = _write_tables(
        tmp_path,
        matches=[
            ("m1", "2026-04-01T00:00:00"),
            ("m2", "2026-04-02T00:00:00"),
            ("m3", "2026-04-03T00:00:00"),
        ],
        vetoes=(
            _veto_rows("m1", POOL_A)
            + [(m2, name) for m2, name in _veto_rows("m2", POOL_A[:6])]
            + _veto_rows("m3", POOL_A)
        ),
    )
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    veto_df = pd.read_parquet(version_dir / "veto_actions.parquet")
    entries, flags = derive_map_pools.build_match_pools(matches_df, veto_df)
    runs, _ = derive_map_pools.group_runs(entries)
    incomplete = [f for f in flags if f["type"] == "incomplete_veto"]
    assert len(incomplete) == 1
    assert incomplete[0]["match_id"] == "m2"
    assert incomplete[0]["map_count"] == 6
    assert len(runs) == 1
    assert runs[0]["n_matches"] == 2
    assert runs[0]["match_ids_head"] == ["m1", "m3"]


def test_pool_flip_flagged(tmp_path):
    # A single-match run sandwiched between two runs of the same other
    # pool is flagged as a pool_flip, not a real rotation.
    version_dir = _write_tables(
        tmp_path,
        matches=[
            ("m1", "2026-04-01T00:00:00"),
            ("m2", "2026-04-02T00:00:00"),
            ("m3", "2026-04-03T00:00:00"),
        ],
        vetoes=(
            _veto_rows("m1", POOL_A)
            + _veto_rows("m2", POOL_B)
            + _veto_rows("m3", POOL_A)
        ),
    )
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    veto_df = pd.read_parquet(version_dir / "veto_actions.parquet")
    entries, _ = derive_map_pools.build_match_pools(matches_df, veto_df)
    runs, flip_flags = derive_map_pools.group_runs(entries)
    assert len(runs) == 3
    assert [f["type"] for f in flip_flags] == ["pool_flip"]
    assert flip_flags[0]["match_id"] == "m2"


def test_map_name_normalisation_merges(tmp_path):
    # A whitespace/case variant of a map name (" ascent" vs "Ascent")
    # normalises to the same name, so the two matches share one run.
    pool_a2 = [
        "Abyss", " ascent", "Haven", "Lotus", "Split", "Summit",
        "Sunset",
    ]
    version_dir = _write_tables(
        tmp_path,
        matches=[
            ("m1", "2026-04-01T00:00:00"),
            ("m2", "2026-04-02T00:00:00"),
        ],
        vetoes=_veto_rows("m1", POOL_A) + _veto_rows("m2", pool_a2),
    )
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    veto_df = pd.read_parquet(version_dir / "veto_actions.parquet")
    entries, flags = derive_map_pools.build_match_pools(matches_df, veto_df)
    runs, _ = derive_map_pools.group_runs(entries)
    assert flags == []
    assert len(runs) == 1
    assert runs[0]["n_matches"] == 2
    assert runs[0]["pool"] == sorted(POOL_A)


def test_shuffled_input_gives_identical_output(tmp_path):
    # The tool sorts by (date, match_id) and sorts flags by (date,
    # match_id) too, so shuffling the input rows yields the same runs
    # and the same (non-empty) flags.
    matches = [
        ("m1", "2026-04-01T00:00:00"),
        ("m2", "2026-04-02T00:00:00"),
        ("m3", "2026-05-10T00:00:00"),
        ("m4", "2026-04-03T00:00:00"),
        ("m5", None),
    ]
    vetoes = (
        _veto_rows("m1", POOL_A)
        + _veto_rows("m2", POOL_A)
        + _veto_rows("m3", POOL_B)
        + _veto_rows("m4", POOL_A[:1])
    )

    def derive(match_rows, veto_rows):
        matches_df = pd.DataFrame(
            match_rows, columns=["match_id", "date"]
        )
        veto_df = pd.DataFrame(veto_rows, columns=["match_id", "map_name"])
        entries, flags = derive_map_pools.build_match_pools(
            matches_df, veto_df
        )
        runs, flips = derive_map_pools.group_runs(entries)
        return runs, flags + flips

    runs_a, flags_a = derive(matches, vetoes)
    runs_b, flags_b = derive(
        list(reversed(matches)), list(reversed(vetoes))
    )
    assert runs_a == runs_b
    assert flags_a == flags_b
    # The flags are non-empty (m4 incomplete, m5 missing date) and in a
    # deterministic order, so the assertion above is meaningful.
    incomplete = [f for f in flags_a if f["type"] == "incomplete_veto"]
    assert [f["match_id"] for f in incomplete] == ["m4", "m5"]


def test_unparseable_date_flagged_not_raised():
    # An unparseable non-null date flags the match as incomplete
    # (reason unparseable_date) instead of raising ValueError, matching
    # the docstring and keeping the CLI on its documented exit codes.
    matches_df = pd.DataFrame(
        [("m1", "not-a-date")], columns=["match_id", "date"]
    )
    veto_df = pd.DataFrame(
        _veto_rows("m1", POOL_A), columns=["match_id", "map_name"]
    )
    entries, flags = derive_map_pools.build_match_pools(
        matches_df, veto_df
    )
    assert entries == []
    assert len(flags) == 1
    assert flags[0]["type"] == "incomplete_veto"
    assert flags[0]["reason"] == "unparseable_date"
    assert flags[0]["match_id"] == "m1"


def test_main_unparseable_date_returns_2_not_traceback(tmp_path):
    # The CLI maps an unparseable-date dataset to exit 2 (input loaded,
    # but no complete veto) rather than crashing with a traceback.
    _write_tables(
        tmp_path,
        matches=[("m1", "not-a-date")],
        vetoes=_veto_rows("m1", POOL_A),
    )
    assert derive_map_pools.main(
        ["--output-dir", str(tmp_path), "--version", "v1"]
    ) == 2


def test_main_missing_table_returns_1(tmp_path):
    # A missing veto_actions table is an input error -> exit 1.
    _write_tables(
        tmp_path,
        matches=[("m1", "2026-04-01T00:00:00")],
        vetoes=[],
    )
    # Remove the veto table to simulate it being absent.
    (tmp_path / "v1" / "veto_actions.parquet").unlink()
    assert derive_map_pools.main(
        ["--output-dir", str(tmp_path), "--version", "v1"]
    ) == 1


def test_main_no_complete_veto_returns_2(tmp_path):
    # The input loads but every match has an incomplete veto -> exit 2.
    _write_tables(
        tmp_path,
        matches=[("m1", "2026-04-01T00:00:00")],
        vetoes=_veto_rows("m1", POOL_A[:6]),
    )
    assert derive_map_pools.main(
        ["--output-dir", str(tmp_path), "--version", "v1"]
    ) == 2


def test_main_end_to_end_writes_json(tmp_path):
    # A complete veto produces a run, writes map_pool_runs.json with the
    # documented schema, and returns 0.
    _write_tables(
        tmp_path,
        matches=[("m1", "2026-04-01T00:00:00")],
        vetoes=_veto_rows("m1", POOL_A),
    )
    rc = derive_map_pools.main(
        ["--output-dir", str(tmp_path), "--version", "v1"]
    )
    assert rc == 0
    payload = json.loads(
        (tmp_path / "v1" / "map_pool_runs.json").read_text()
    )
    assert payload["schema_version"] == 1
    assert len(payload["runs"]) == 1
    assert payload["runs"][0]["pool"] == sorted(POOL_A)
    assert payload["runs"][0]["n_matches"] == 1
    assert payload["flags"] == []


def test_main_zero_matches_returns_1(tmp_path):
    # An empty matches table is an input error -> exit 1.
    _write_tables(tmp_path, matches=[], vetoes=[])
    assert derive_map_pools.main(
        ["--output-dir", str(tmp_path), "--version", "v1"]
    ) == 1
