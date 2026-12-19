"""Fast synthetic tests for drivers.diagnose_rating_graph (M47.5)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from drivers import diagnose_rating_graph as diagnose


def _tables():
    """Build a synthetic four-region table with two international events.

    Returns:
        A ``(matches_df, maps_df)`` tuple with four league matches on
        2026-01-05 and two two-day international events (2026-02-02/03
        and 2026-02-23/24) that connect all four regions only by the
        second event.

    Raises:
        Nothing.
    """
    rows = [
        ("L_A", "2026-01-05", "A1", "A2", "A", "League A"),
        ("L_B", "2026-01-05", "B1", "B2", "B", "League B"),
        ("L_C", "2026-01-05", "C1", "C2", "C", "League C"),
        ("L_D", "2026-01-05", "D1", "D2", "D", "League D"),
        (
            "E1_0",
            "2026-02-02",
            "A1",
            "B1",
            "international",
            "Masters One",
        ),
        (
            "E1_1",
            "2026-02-03",
            "B1",
            "C1",
            "international",
            "Masters One",
        ),
        (
            "E2_0",
            "2026-02-23",
            "A1",
            "D1",
            "international",
            "Masters Two",
        ),
        (
            "E2_1",
            "2026-02-24",
            "A1",
            "D1",
            "international",
            "Masters Two",
        ),
    ]
    match_rows = [
        {
            "match_id": match_id,
            "date": date,
            "team1_id": team1,
            "team2_id": team2,
            "status": "completed",
            "region": region,
            "event_name": event_name,
        }
        for match_id, date, team1, team2, region, event_name in rows
    ]
    map_rows = [
        {
            "match_id": match_id,
            "map_index": 0,
            "map_name": "Haven",
            "team1_score": 13,
            "team2_score": 8,
            "winner": team1,
        }
        for match_id, _date, team1, _team2, _region, _event in rows
    ]
    return pd.DataFrame(match_rows), pd.DataFrame(map_rows)


# auto_cutoffs includes Mondays, event starts and days after event ends.
def test_auto_cutoffs_and_report(tmp_path, monkeypatch):
    matches_df, maps_df = _tables()
    expected = sorted(
        {
            "2026-01-05",
            "2026-01-12",
            "2026-01-19",
            "2026-01-26",
            "2026-02-02",
            "2026-02-09",
            "2026-02-16",
            "2026-02-23",
            "2026-03-02",
            "2026-02-04",
            "2026-02-25",
        }
    )
    assert diagnose.auto_cutoffs(matches_df) == expected
    monkeypatch.setattr(
        diagnose,
        "_load_tables",
        lambda output_dir, version: (matches_df, maps_df),
    )
    report_path = tmp_path / "report.json"
    exit_code = diagnose.main(
        [
            "--version",
            "world2026",
            "--output-dir",
            str(tmp_path),
            "--report-path",
            str(report_path),
        ]
    )
    assert exit_code == 0
    report = json.loads(report_path.read_text())
    assert report["summary"]["first_connected_cutoff"] == "2026-02-25"
    gated_entries = {
        entry["date"]: entry["gated_regions"]
        for entry in report["summary"]["cutoffs_with_gated_regions"]
    }
    assert gated_entries["2026-02-04"] == ["D"]
    blocks = {block["date"]: block for block in report["blocks"]}
    side_block = blocks["2026-02-04"]
    assert side_block["main_component"] == ["A", "B", "C"]
    assert side_block["gated_regions"] == ["D"]
    assert side_block["team_graph"]["n_components"] == 2
    assert side_block["n_completed_matches_before"] == 6
    with pytest.raises(SystemExit):
        diagnose.parse_args(["--report-path", "x_model.json"])
