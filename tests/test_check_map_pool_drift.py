"""Tests for the P37 soft map-pool drift check (offline)."""

import logging
from datetime import date

import pandas as pd

from drivers import check_map_pool_drift as drift_check
from utils.config import Config, Era, load_config

POOL = (
    "Abyss", "Ascent", "Haven", "Lotus", "Split", "Summit", "Sunset",
)

# The 2027 Kickoff pool (Pearl replaces Sunset), live from 2027-01-01.
PEARL_POOL = (
    "Abyss", "Ascent", "Haven", "Lotus", "Pearl", "Split", "Summit",
)


def _config():
    """Build a minimal Config with one open-ended active era.

    Args:
        Nothing.

    Returns:
        A :class:`utils.config.Config` whose active era starts
        2026-08-17 with exactly :data:`POOL`.

    Raises:
        Nothing.
    """
    era = Era(
        name="2026-abyss",
        start=date(2026, 8, 17),
        end=None,
        map_pool=POOL,
    )
    return Config(
        region="emea",
        eras=(era,),
        active_era=era,
        event_urls=(
            "https://www.vlr.gg/event/matches/1/a/?group=completed",
        ),
    )


def _tables(matches, veto_maps_by_id):
    """Build synthetic matches and veto_actions DataFrames.

    Args:
        matches: Sequence of ``(match_id, date_str)`` tuples.
        veto_maps_by_id: Mapping match_id to sequence of map names.

    Returns:
        A ``(matches_df, veto_df)`` tuple.

    Raises:
        Nothing.
    """
    matches_df = pd.DataFrame(
        matches, columns=["match_id", "date"]
    )
    veto_rows = [
        {"match_id": match_id, "map_name": map_name}
        for match_id, map_names in veto_maps_by_id.items()
        for map_name in map_names
    ]
    veto_df = pd.DataFrame(veto_rows, columns=["match_id", "map_name"])
    return matches_df, veto_df


def test_matching_active_era_pool_has_no_drift():
    # A complete-veto match on the configured active-era pool is clean.
    matches_df, veto_df = _tables(
        [("m1", "2026-09-01T10:00:00")], {"m1": POOL}
    )
    assert drift_check.find_pool_drift(
        matches_df, veto_df, _config()
    ) == []


def test_different_pool_after_era_start_is_drift():
    # A post-start match whose 7-map pool differs is reported once.
    other = tuple("Breeze" if m == "Abyss" else m for m in POOL)
    matches_df, veto_df = _tables(
        [("m1", "2026-09-01T10:00:00")], {"m1": other}
    )
    drift = drift_check.find_pool_drift(matches_df, veto_df, _config())
    assert len(drift) == 1
    assert drift[0]["match_id"] == "m1"
    assert drift[0]["era"] == "2026-abyss"
    assert set(drift[0]["pool"]) == set(other)
    assert set(drift[0]["era_pool"]) == set(POOL)


def test_match_before_active_era_start_is_ignored():
    # Matches before the active era start are never checked.
    other = tuple("Breeze" if m == "Abyss" else m for m in POOL)
    matches_df, veto_df = _tables(
        [("m1", "2026-07-01T10:00:00")], {"m1": other}
    )
    assert drift_check.find_pool_drift(
        matches_df, veto_df, _config()
    ) == []


def test_real_config_2027_pearl_pool_has_no_drift():
    # M53: with the real config, a 2027-01-11 match vetoing the Pearl
    # pool matches the active 2027-kickoff-pearl era.
    matches_df, veto_df = _tables(
        [("m1", "2027-01-11T10:00:00")], {"m1": PEARL_POOL}
    )
    assert drift_check.find_pool_drift(
        matches_df, veto_df, load_config()
    ) == []


def test_real_config_2027_sunset_pool_is_drift():
    # M53: a 2027-01-11 match still vetoing the retired Sunset pool is
    # one drift entry naming the 2027-kickoff-pearl era.
    matches_df, veto_df = _tables(
        [("m1", "2027-01-11T10:00:00")], {"m1": POOL}
    )
    drift = drift_check.find_pool_drift(
        matches_df, veto_df, load_config()
    )
    assert len(drift) == 1
    assert drift[0]["match_id"] == "m1"
    assert drift[0]["era"] == "2027-kickoff-pearl"
    assert set(drift[0]["era_pool"]) == set(PEARL_POOL)


def test_real_config_2026_december_match_skipped():
    # Matches before active_era.start (2027-01-01) are skipped even if
    # their pool differs from the active era's.
    for pool in (POOL, PEARL_POOL):
        matches_df, veto_df = _tables(
            [("m1", "2026-12-15T10:00:00")], {"m1": pool}
        )
        assert drift_check.find_pool_drift(
            matches_df, veto_df, load_config()
        ) == []


def test_missing_table_returns_2(tmp_path):
    # A missing version table is an input error (exit 2).
    assert drift_check.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--summary", str(tmp_path / "summary.md"),
        ]
    ) == 2


def test_summary_file_contains_count_and_warns(tmp_path, caplog):
    # The summary line contains the drift count and the warning lists
    # the count and up to five match ids.
    caplog.set_level(logging.WARNING)
    version_dir = tmp_path / "world"
    version_dir.mkdir()
    other = tuple("Breeze" if m == "Abyss" else m for m in POOL)
    ids = [f"m{i}" for i in range(1, 7)]
    matches = [(mid, "2026-09-01T10:00:00") for mid in ids]
    matches_df, veto_df = _tables(
        matches, {mid: other for mid in ids}
    )
    matches_df.to_parquet(version_dir / "matches.parquet")
    veto_df.to_parquet(version_dir / "veto_actions.parquet")
    summary = tmp_path / "summary.md"
    rc = drift_check.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--summary", str(summary),
        ],
        config=_config(),
    )
    assert rc == 0
    text = summary.read_text(encoding="utf-8")
    assert "6" in text
    assert "m1" in text
    assert "m6" not in text  # capped at five match ids
    assert "6 match" in caplog.text


def _write_world_tables(tmp_path, matches, other):
    """Write world tables with a drifting pool for every match.

    Args:
        tmp_path: The pytest temporary directory.
        matches: Sequence of ``(match_id, date_str)`` tuples.
        other: The drifting pool tuple.

    Returns:
        The ``world`` version directory path.

    Raises:
        OSError: If a Parquet write fails.
    """
    version_dir = tmp_path / "world"
    version_dir.mkdir()
    matches_df, veto_df = _tables(
        matches, {mid: other for mid, _ in matches}
    )
    matches_df.to_parquet(version_dir / "matches.parquet")
    veto_df.to_parquet(version_dir / "veto_actions.parquet")
    return version_dir


def test_known_matches_excluded_from_count_and_warning(
    tmp_path, caplog
):
    # A drifting match on/before ignore_through is known: not counted
    # in N, not logged as WARNING, summarised as known.
    other = tuple("Breeze" if m == "Abyss" else m for m in POOL)
    _write_world_tables(
        tmp_path,
        [
            ("known1", "2026-08-19T10:00:00"),
            ("new1", "2026-09-01T10:00:00"),
        ],
        other,
    )
    automation = tmp_path / "automation.json"
    automation.write_text(
        '{"map_pool_drift": {"ignore_through": "2026-08-20"}}\n',
        encoding="utf-8",
    )
    summary = tmp_path / "summary.md"
    caplog.set_level(logging.WARNING)
    rc = drift_check.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--automation", str(automation),
            "--summary", str(summary),
        ],
        config=_config(),
    )
    assert rc == 0
    text = summary.read_text(encoding="utf-8")
    assert (
        "map-pool drift: 1 match(es) "
        "(1 known through 2026-08-20 ignored)"
    ) in text
    assert "new1" in text
    assert "known1" not in text
    warning_text = "\n".join(
        r.message for r in caplog.records if r.levelname == "WARNING"
    )
    assert "new1" in warning_text
    assert "known1" not in warning_text
    assert "1 match(es)" in warning_text


def test_missing_automation_file_or_section_means_no_ignore(tmp_path):
    # A missing file or a file without map_pool_drift ignores nothing.
    other = tuple("Breeze" if m == "Abyss" else m for m in POOL)
    _write_world_tables(
        tmp_path,
        [
            ("m1", "2026-08-19T10:00:00"),
            ("m2", "2026-09-01T10:00:00"),
        ],
        other,
    )
    summary = tmp_path / "summary.md"
    rc = drift_check.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--automation", str(tmp_path / "missing.json"),
            "--summary", str(summary),
        ],
        config=_config(),
    )
    assert rc == 0
    assert "map-pool drift: 2 match(es)" in summary.read_text(
        encoding="utf-8"
    )
    no_section = tmp_path / "no_section.json"
    no_section.write_text('{"artifact_delta": {}}\n', encoding="utf-8")
    summary2 = tmp_path / "summary2.md"
    rc = drift_check.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--automation", str(no_section),
            "--summary", str(summary2),
        ],
        config=_config(),
    )
    assert rc == 0
    assert "known" not in summary2.read_text(encoding="utf-8")


def test_bad_ignore_through_date_returns_2(tmp_path, caplog):
    # An invalid ignore_through date is a config error (exit 2).
    other = tuple("Breeze" if m == "Abyss" else m for m in POOL)
    _write_world_tables(
        tmp_path, [("m1", "2026-09-01T10:00:00")], other
    )
    automation = tmp_path / "automation.json"
    automation.write_text(
        '{"map_pool_drift": {"ignore_through": "not-a-date"}}\n',
        encoding="utf-8",
    )
    rc = drift_check.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--automation", str(automation),
            "--summary", str(tmp_path / "summary.md"),
        ]
    )
    assert rc == 2
    assert "--automation" in caplog.text


def test_github_output_gets_unignored_drift_count(
    tmp_path, monkeypatch
):
    # GITHUB_OUTPUT receives drift_count=N counting unignored matches.
    other = tuple("Breeze" if m == "Abyss" else m for m in POOL)
    _write_world_tables(
        tmp_path,
        [
            ("known1", "2026-08-19T10:00:00"),
            ("new1", "2026-09-01T10:00:00"),
        ],
        other,
    )
    automation = tmp_path / "automation.json"
    automation.write_text(
        '{"map_pool_drift": {"ignore_through": "2026-08-20"}}\n',
        encoding="utf-8",
    )
    gh_out = tmp_path / "gh_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    rc = drift_check.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--automation", str(automation),
            "--summary", str(tmp_path / "summary.md"),
        ],
        config=_config(),
    )
    assert rc == 0
    assert gh_out.read_text(encoding="utf-8").endswith(
        "drift_count=1\n"
    )


def test_no_github_output_env_writes_nothing_extra(
    tmp_path, monkeypatch
):
    # Without GITHUB_OUTPUT no extra output file is created.
    other = tuple("Breeze" if m == "Abyss" else m for m in POOL)
    _write_world_tables(
        tmp_path, [("m1", "2026-09-01T10:00:00")], other
    )
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    summary = tmp_path / "summary.md"
    summary.write_text("", encoding="utf-8")
    before = sorted(p.name for p in tmp_path.iterdir())
    rc = drift_check.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--automation", str(tmp_path / "missing.json"),
            "--summary", str(summary),
        ],
        config=_config(),
    )
    assert rc == 0
    after = sorted(p.name for p in tmp_path.iterdir())
    assert after == before
