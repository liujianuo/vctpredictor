"""Tests for the M43b team identity resolver (``drivers.resolve_identities``).

All synthetic: compact match specs are turned into ``matches`` /
``player_map_stats`` DataFrames, then the pure
:func:`resolve_identities` (or the CLI :func:`main`) is exercised.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from drivers import resolve_identities as ri


def _frames(specs):
    """Build ``(matches_df, pms_df)`` from compact match specs.

    Each spec is ``(match_id, date, t1_id, t1_name, t1_ids, t2_id,
    t2_name, t2_ids)`` where the id lists are the side's first-map
    player ids (strings, or ``None`` entries for nulls). Every player
    row is written on ``map_index`` 0.

    Args:
        specs: The list of match specs.

    Returns:
        A ``(matches_df, player_map_stats_df)`` tuple.

    Raises:
        Nothing.
    """
    match_rows = []
    pms_rows = []
    for (
        match_id,
        date,
        t1_id,
        t1_name,
        t1_ids,
        t2_id,
        t2_name,
        t2_ids,
    ) in specs:
        match_rows.append(
            {
                "match_id": match_id,
                "date": date,
                "team1_name": t1_name,
                "team1_id": t1_id,
                "team2_name": t2_name,
                "team2_id": t2_id,
            }
        )
        for pid in t1_ids:
            pms_rows.append(
                {
                    "match_id": match_id,
                    "map_index": 0,
                    "player_id": pid,
                    "team_name": t1_name,
                }
            )
        for pid in t2_ids:
            pms_rows.append(
                {
                    "match_id": match_id,
                    "map_index": 0,
                    "player_id": pid,
                    "team_name": t2_name,
                }
            )
    return pd.DataFrame(match_rows), pd.DataFrame(pms_rows)


def _resolve(specs, overrides=None):
    """Resolve compact specs and return ``(rows, events, unresolved)``.

    Args:
        specs: The list of match specs (already chronological).
        overrides: An overrides dict (default ``{}``).

    Returns:
        The ``(rows, events, unresolved)`` triple from
        :func:`resolve_identities` (the ``overrides_applied`` count is
        dropped).

    Raises:
        Nothing.
    """
    matches_df, pms_df = _frames(specs)
    sides = ri.build_side_rosters(matches_df, pms_df)
    rows, events, unresolved, _ = ri.resolve_identities(
        sides, overrides or {}
    )
    return rows, events, unresolved


A = ["a1", "a2", "a3", "a4", "a5"]
B = ["b1", "b2", "b3", "b4", "b5"]


def test_stable_rosters_give_two_identities():
    # Three matches between the same two starting fives give two
    # identities (one per side), with new,new then continue...
    rows, _events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
            ("m2", "2026-01-08", "tA", "Alpha", A, "tB", "Beta", B),
            ("m3", "2026-01-15", "tA", "Alpha", A, "tB", "Beta", B),
        ]
    )
    assert unresolved == []
    assert [r["decision"] for r in rows] == [
        "new", "new", "continue", "continue", "continue", "continue",
    ]
    assert {r["team_identity_id"] for r in rows} == {"tA@m1", "tB@m1"}
    assert all(r["retained"] == 5 for r in rows if r["decision"] == "continue")


def test_rebrand_carries_identity():
    # 4 of 5 retained with a new team id/name continues the identity and
    # emits one carry event.
    A2 = ["a1", "a2", "a3", "a4", "x1"]
    rows, events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
            ("m2", "2026-01-08", "tA2", "Alpha Reborn", A2, "tB", "Beta", B),
        ]
    )
    assert unresolved == []
    carries = [e for e in events if e["type"] == "carry"]
    assert len(carries) == 1
    carry = carries[0]
    assert carry["from_team_id"] == "tA"
    assert carry["to_team_id"] == "tA2"
    assert carry["retained"] == 4
    assert rows[2]["team_identity_id"] == "tA@m1"


def test_three_retained_continues_and_two_retained_terminates():
    # 3 retained continues (boundary); 2 retained on the same team page
    # founds a new identity and terminates the old one.
    A3 = ["a1", "a2", "a3", "x1", "x2"]
    A2 = ["a1", "a2", "x3", "x4", "x5"]
    rows, events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
            ("m2", "2026-01-08", "tA", "Alpha", A3, "tB", "Beta", B),
            ("m3", "2026-01-15", "tA", "Alpha", A2, "tB", "Beta", B),
        ]
    )
    assert unresolved == []
    assert rows[2]["decision"] == "continue"
    assert rows[2]["retained"] == 3
    assert rows[4]["decision"] == "new"
    terminates = [e for e in events if e["type"] == "terminate"]
    assert len(terminates) == 1
    assert terminates[0]["overlap"] == 2
    assert terminates[0]["new_identity_id"] == "tA@m3"


def test_chained_drift_keeps_one_identity():
    # Six matches swapping one player each time: the final roster is
    # disjoint from the first, and there is still a single identity.
    specs = []
    roster = list(A)
    specs.append(
        ("m1", "2026-01-01", "tA", "Alpha", roster, "tB", "Beta", B)
    )
    for i in range(1, 6):
        roster = list(roster)
        roster[i - 1] = f"swap{i}"
        specs.append(
            (f"m{i + 1}", f"2026-01-{i + 1:02d}", "tA", "Alpha",
             roster, "tB", "Beta", B)
        )
    rows, _events, unresolved = _resolve(specs)
    assert unresolved == []
    assert {r["team_identity_id"] for r in rows} == {"tA@m1", "tB@m1"}
    # The final Alpha roster is disjoint from the first.
    assert set(roster) & set(A) == set()


def test_split_three_carries_two_is_new():
    # X's five split 3/2 across two NEW pages: the 3-side carries X
    # regardless of its new team id, the 2-side is new.
    rows, _events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
            (
                "m2", "2026-01-08",
                "tC", "Gamma", ["a1", "a2", "a3", "x1", "x2"],
                "tD", "Delta", ["a4", "a5", "y1", "y2", "y3"],
            ),
        ]
    )
    assert unresolved == []
    assert rows[2]["team_identity_id"] == "tA@m1"  # 3 retained -> X
    assert rows[3]["decision"] == "new"  # 2 retained -> new


def test_incomplete_rosters_are_unresolved_and_stale_table_removed(tmp_path):
    # 4 ids, a null id, no rows, and identical side names all produce
    # unresolved records; main exits 3, writes only the report, and
    # removes a stale team_identities.parquet.
    specs = [
        ("m1", "2026-01-01", "tA", "Alpha", ["a1", "a2", "a3", "a4"], "tB",
         "Beta", B),
        ("m2", "2026-01-08", "tA", "Alpha", ["a1", "a2", "a3", "a4", None],
         "tB", "Beta", B),
        ("m3", "2026-01-15", "tA", "Alpha", [], "tB", "Beta", B),
        ("m4", "2026-01-22", "tA", "Same", A, "tB", "Same", B),
    ]
    matches_df, pms_df = _frames(specs)
    out = tmp_path
    (out / "v1").mkdir(parents=True)
    matches_df.to_parquet(out / "v1" / "matches.parquet", index=False)
    pms_df.to_parquet(out / "v1" / "player_map_stats.parquet", index=False)
    # Stale table.
    stale = out / "v1" / "team_identities.parquet"
    pd.DataFrame(columns=ri._TABLE_COLUMNS).to_parquet(stale, index=False)

    code = ri.main(
        ["--output-dir", str(out), "--version", "v1",
         "--overrides", _empty_overrides(tmp_path)]
    )
    assert code == 3
    report = json.loads((out / "v1" / "identity_transitions.json").read_text())
    assert len(report["unresolved"]) == 5
    reasons = {u["reason"] for u in report["unresolved"]}
    assert "incomplete_roster" in reasons
    assert "indistinguishable_sides" in reasons
    assert not stale.exists()


def test_multiple_predecessors_unresolved():
    # A roster sharing 3 ids with each of two identities is unresolved
    # and lists both.
    R1 = ["p1", "p2", "p3", "x1", "x2"]
    R2 = ["p1", "y1", "y2", "y3", "y4"]
    _rows, _events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", R1, "tB", "Beta", R2),
            ("m2", "2026-01-08", "tA", "Alpha", R1, "tB", "Beta", R2),
            (
                "m3", "2026-01-15",
                "tC", "Gamma",
                ["p1", "p2", "p3", "y1", "y2"],
                "tD", "Delta", ["z1", "z2", "z3", "z4", "z5"],
            ),
        ]
    )
    assert len(unresolved) == 1
    assert unresolved[0]["reason"] == "multiple_predecessors"
    assert "tA@m1" in unresolved[0]["detail"]
    assert "tB@m1" in unresolved[0]["detail"]


def test_both_sides_same_identity_unresolved():
    # If both sides of a match resolve to the same identity, both are
    # unresolved.
    _rows, _events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
            (
                "m2", "2026-01-08",
                "tA", "Alpha", A,
                "tB", "Beta", A,  # Beta's roster is now Alpha's five
            ),
        ]
    )
    assert len(unresolved) == 2
    assert all(u["reason"] == "both_sides_same_identity" for u in unresolved)


def test_first_map_roster_ignores_later_map_substitute():
    # A substitute appearing only on map 2 must not widen the roster:
    # the first map's five ids resolve, while the union across maps
    # (six ids) would be incomplete.
    match_rows = [
        {
            "match_id": "m1",
            "date": "2026-01-01",
            "team1_name": "Alpha",
            "team1_id": "tA",
            "team2_name": "Beta",
            "team2_id": "tB",
        }
    ]
    pms_rows = []
    for pid in A:
        pms_rows.append(
            {"match_id": "m1", "map_index": 0, "player_id": pid,
             "team_name": "Alpha"}
        )
    for pid in B:
        pms_rows.append(
            {"match_id": "m1", "map_index": 0, "player_id": pid,
             "team_name": "Beta"}
        )
    for pid in ["sub", "a2", "a3", "a4", "a5"]:
        pms_rows.append(
            {"match_id": "m1", "map_index": 1, "player_id": pid,
             "team_name": "Alpha"}
        )
    for pid in B:
        pms_rows.append(
            {"match_id": "m1", "map_index": 1, "player_id": pid,
             "team_name": "Beta"}
        )
    matches_df = pd.DataFrame(match_rows)
    pms_df = pd.DataFrame(pms_rows)
    sides = ri.build_side_rosters(matches_df, pms_df)
    assert sides[0]["roster"] == frozenset(A)
    _rows, _events, unresolved, _ = ri.resolve_identities(sides, {})
    assert unresolved == []


def test_override_roster_fixes_incomplete():
    # A roster override replaces an incomplete roster and lets the rule
    # run normally.
    override = {
        ("m1", 1): {
            "action": "roster",
            "reason": "missing one id",
            "player_ids": ["a1", "a2", "a3", "a4", "a5"],
        }
    }
    rows, _events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", ["a1", "a2", "a3", "a4"],
             "tB", "Beta", B),
        ],
        override,
    )
    assert unresolved == []
    assert rows[0]["decision"] == "override_roster_new"


def test_override_new_forces_split():
    # new forces a split even at 4 retained.
    override = {
        ("m2", 1): {"action": "new", "reason": "deliberate split"}
    }
    rows, _events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
            (
                "m2", "2026-01-08",
                "tA", "Alpha", ["a1", "a2", "a3", "a4", "x1"],
                "tB", "Beta", B,
            ),
        ],
        override,
    )
    assert unresolved == []
    assert rows[2]["decision"] == "override_new"
    assert rows[2]["team_identity_id"] == "tA@m2"


def test_override_continue_links_at_zero_retained():
    # continue forces continuation of an earlier side even at 0 retained.
    override = {
        ("m2", 1): {
            "action": "continue",
            "reason": "manual merge",
            "from_match_id": "m1",
            "from_side": 1,
        }
    }
    rows, _events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
            (
                "m2", "2026-01-08",
                "tA", "Alpha", ["x1", "x2", "x3", "x4", "x5"],
                "tB", "Beta", B,
            ),
        ],
        override,
    )
    assert unresolved == []
    assert rows[2]["decision"] == "override_continue"
    assert rows[2]["retained"] == 0
    assert rows[2]["team_identity_id"] == "tA@m1"


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema_version": 2, "overrides": []},
        {"schema_version": 1, "overrides": [
            {"match_id": "m1", "side": 1, "action": "bogus", "reason": "x"},
        ]},
        {"schema_version": 1, "overrides": [
            {"match_id": "m1", "side": 1, "action": "new", "reason": ""},
        ]},
        {"schema_version": 1, "overrides": [
            {"match_id": "m1", "side": 1, "action": "new", "reason": "x"},
            {"match_id": "m1", "side": 1, "action": "new", "reason": "y"},
        ]},
        {"schema_version": 1, "overrides": [
            {"match_id": "m1", "side": 1, "action": "roster",
             "reason": "x", "player_ids": ["a", "b", "c", "d", "a"]},
        ]},
        {"schema_version": 1, "overrides": [
            {"match_id": "m1", "side": 1, "action": "continue",
             "reason": "x"},
        ]},
    ],
)
def test_override_validation_exits_2(tmp_path, overrides):
    # Each structural override error gives exit 2 with the entry index
    # (or schema) in the message.
    path = tmp_path / "overrides.json"
    path.write_text(json.dumps(overrides))
    code = ri.main(["--overrides", str(path)])
    assert code == 2


def test_override_continue_source_unresolved():
    # A continue whose source is unresolved is reported, not exit 2.
    override = {
        ("m2", 1): {
            "action": "continue",
            "reason": "manual merge",
            "from_match_id": "m1",
            "from_side": 2,  # side 2 of m1 has an incomplete roster
        }
    }
    _rows, _events, unresolved = _resolve(
        [
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", ["b1", "b2"]),
            (
                "m2", "2026-01-08",
                "tA", "Alpha", A,
                "tB", "Beta", B,
            ),
        ],
        override,
    )
    # side 2 of m1 is already incomplete/unresolved; m2 side 1's continue
    # source is m1 side 2, which is unresolved.
    assert any(u["reason"] == "override_source_unresolved" for u in unresolved)


def test_ordering_same_date_and_null_date(tmp_path):
    # Matches on the same date process by match_id; a null date exits 1.
    matches_df, pms_df = _frames(
        [
            ("m2", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
        ]
    )
    out = tmp_path
    (out / "v1").mkdir(parents=True)
    matches_df.to_parquet(out / "v1" / "matches.parquet", index=False)
    pms_df.to_parquet(out / "v1" / "player_map_stats.parquet", index=False)
    code = ri.main(
        ["--output-dir", str(out), "--version", "v1",
         "--overrides", _empty_overrides(tmp_path)]
    )
    assert code == 0
    table = pd.read_parquet(out / "v1" / "team_identities.parquet")
    assert list(table["match_id"])[:2] == ["m1", "m1"]  # m1 sorts first

    # Null date -> exit 1.
    matches_null, pms_null = _frames(
        [("m1", None, "tA", "Alpha", A, "tB", "Beta", B)]
    )
    (out / "v2").mkdir(parents=True)
    matches_null.to_parquet(out / "v2" / "matches.parquet", index=False)
    pms_null.to_parquet(out / "v2" / "player_map_stats.parquet", index=False)
    code = ri.main(
        ["--output-dir", str(out), "--version", "v2",
         "--overrides", _empty_overrides(tmp_path)]
    )
    assert code == 1


def test_happy_path_driver_and_report_shape(tmp_path):
    # A fully-resolved run exits 0, writes the table with exact columns,
    # and the report with the exact keys.
    matches_df, pms_df = _frames(
        [
            ("m1", "2026-01-01", "tA", "Alpha", A, "tB", "Beta", B),
            ("m2", "2026-01-08", "tA", "Alpha", A, "tB", "Beta", B),
        ]
    )
    out = tmp_path
    (out / "v1").mkdir(parents=True)
    matches_df.to_parquet(out / "v1" / "matches.parquet", index=False)
    pms_df.to_parquet(out / "v1" / "player_map_stats.parquet", index=False)
    code = ri.main(
        ["--output-dir", str(out), "--version", "v1",
         "--overrides", _empty_overrides(tmp_path)]
    )
    assert code == 0
    table = pd.read_parquet(out / "v1" / "team_identities.parquet")
    assert list(table.columns) == list(ri._TABLE_COLUMNS)
    report = json.loads(
        (out / "v1" / "identity_transitions.json").read_text()
    )
    assert set(report) == {
        "schema_version", "n_matches", "n_sides", "n_identities",
        "events", "unresolved", "overrides_applied",
    }
    assert report["n_matches"] == 2
    assert report["n_sides"] == 4
    assert report["n_identities"] == 2


def test_repo_overrides_file_loads():
    # The checked-in overrides file is empty and valid.
    path = (
        Path(__file__).resolve().parents[1] / "team_identity_overrides.json"
    )
    assert ri.load_overrides(path) == {}


def _empty_overrides(tmp_path):
    """Write and return the path of an empty overrides file.

    Args:
        tmp_path: The pytest tmp dir.

    Returns:
        The path to a valid empty overrides file.

    Raises:
        OSError: If the file cannot be written.
    """
    path = tmp_path / "empty_overrides.json"
    path.write_text(
        json.dumps({"schema_version": 1, "overrides": []})
    )
    return str(path)
