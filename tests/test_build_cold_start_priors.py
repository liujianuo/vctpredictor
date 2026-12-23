"""Fast synthetic tests for drivers/build_cold_start_priors.py (M55c2).

Covers the delete-first failure policy, the non-model-form early exit,
in-corpus equality with ``in_corpus_initial_ratings``, fixture-cold
detection (debut/new/pre-existing/continue keys), region precedence
(fixture event > starters > None), anchor-only no-roster priors, the
as-of strictness contract, the disjointness assertion, the artifact
shape/sorting and the missing-fixtures / missing-pre-debut soft paths.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from drivers import build_cold_start_priors as bcp
from drivers import cold_start_priors as dsp
from tests.test_cold_start_priors import _synthetic_tables

AS_OF = "2026-09-01T00:00:00"


def _identities_from(matches_df):
    """Build a 1:1 identities table from a matches table.

    Args:
        matches_df: The feature-keyed matches table.

    Returns:
        A ``team_identities``-shaped frame with one row per side.

    Raises:
        Nothing.
    """
    rows = []
    for row in matches_df.itertuples(index=False):
        rows.append(
            {
                "match_id": str(row.match_id),
                "side": 1,
                "team_id": str(row.team1_id),
                "team_identity_id": str(row.team1_id),
            }
        )
        rows.append(
            {
                "match_id": str(row.match_id),
                "side": 2,
                "team_id": str(row.team2_id),
                "team_identity_id": str(row.team2_id),
            }
        )
    return pd.DataFrame(rows)


def _fixture(record_id, event, team_a_id, team_a_name,
             team_b_id="c2", team_b_name="Team C2"):
    """Build one minimal fixture record.

    Args:
        record_id: The fixture match id.
        event: The fixture event string.
        team_a_id: Team A's page id string.
        team_a_name: Team A's scraped name.
        team_b_id: Team B's page id string (defaults to a filler page).
        team_b_name: Team B's scraped name.

    Returns:
        The fixture dict.

    Raises:
        Nothing.
    """
    return {
        "match_id": record_id,
        "event": event,
        "scheduled_at": "2027-01-11T05:00:00",
        "best_of": "Bo3",
        "series_stage": None,
        "team_a_id": team_a_id,
        "team_b_id": team_b_id,
        "team_a_name": team_a_name,
        "team_b_name": team_b_name,
    }


def _setup(tmp_path, monkeypatch, *, fixtures, pre_debut, events,
           as_of=AS_OF, model_form=True, matches_extra=None,
           maps_extra=None, pms_extra=None):
    """Write the synthetic version files and patch the table loaders.

    Args:
        tmp_path: The pytest temporary directory.
        monkeypatch: The pytest monkeypatch fixture.
        fixtures: A list of fixture dicts (or ``None`` for no file).
        pre_debut: A list of pre-debut entry dicts (or ``None``).
        events: A list of tracked-event dicts.
        as_of: The as-of cutoff string.
        model_form: Whether to write ``model_form.json``.
        matches_extra: Optional extra matches rows appended to the
            synthetic matches table.
        maps_extra: Optional extra maps rows appended to the maps
            table.
        pms_extra: Optional extra player_map_stats rows appended to the
            player_map_stats table.

    Returns:
        A dict with ``matches``, ``maps``, ``pms``, ``compact`` and
        ``out_path``.

    Raises:
        Nothing.
    """
    matches_df, maps_df, pms_df, compact = _synthetic_tables()
    if matches_extra:
        matches_df = pd.concat(
            [matches_df, pd.DataFrame(matches_extra)],
            ignore_index=True,
        )
    if maps_extra:
        maps_df = pd.concat(
            [maps_df, pd.DataFrame(maps_extra)], ignore_index=True
        )
    if pms_extra:
        pms_df = pd.concat(
            [pms_df, pd.DataFrame(pms_extra)], ignore_index=True
        )
    version_dir = tmp_path / "world"
    version_dir.mkdir(parents=True, exist_ok=True)
    if model_form:
        (version_dir / "model_form.json").write_text(
            "{}", encoding="utf-8"
        )
    if fixtures is not None:
        (version_dir / "upcoming_fixtures.json").write_text(
            json.dumps({"fixtures": fixtures}), encoding="utf-8"
        )
    if pre_debut is not None:
        (version_dir / "pre_debut_identities.json").write_text(
            json.dumps(
                {"schema_version": 1, "entries": pre_debut}
            ),
            encoding="utf-8",
        )
    (tmp_path / "tracked_events.json").write_text(
        json.dumps({"schema_version": 1, "events": events}),
        encoding="utf-8",
    )
    identities = _identities_from(matches_df)
    monkeypatch.setattr(
        bcp.evaluate, "load_feature_matches_table",
        lambda *a, **k: matches_df,
    )
    monkeypatch.setattr(
        bcp.evaluate, "load_matches_table",
        lambda *a, **k: matches_df,
    )
    monkeypatch.setattr(
        bcp.evaluate, "load_identities_table",
        lambda *a, **k: identities,
    )
    monkeypatch.setattr(
        bcp.evaluate, "load_maps_table",
        lambda *a, **k: maps_df,
    )
    monkeypatch.setattr(
        bcp.evaluate, "load_player_map_stats_table",
        lambda *a, **k: pms_df,
    )
    monkeypatch.setattr(
        bcp.dsp, "load_compact", lambda *a, **k: compact
    )
    return {
        "matches": matches_df,
        "maps": maps_df,
        "pms": pms_df,
        "compact": compact,
        "out_path": version_dir / "cold_start_priors.json",
    }


def _base_pre_debut():
    """Return the standard pre-debut entry list used by the tests.

    Args:
        Nothing.

    Returns:
        A list of pre-debut entry dicts covering debut, new, continue
        and anchor-only no-roster cases.

    Raises:
        Nothing.
    """
    return [
        {
            "page_id": "77777", "decision": "debut", "key": None,
            "page_last_side": None, "roster": ["p1"],
            "team_name": "Debut Team",
        },
        {
            "page_id": "1001", "decision": "new",
            "key": "1001@predebut", "page_last_side": None,
            "roster": ["p1", "p4"], "team_name": "Split Team",
        },
        {
            "page_id": "999", "decision": "continue", "key": "c1",
            "page_last_side": None, "team_name": "Continue Team",
        },
        {
            "page_id": "77778", "decision": "debut", "key": None,
            "page_last_side": None, "roster": [],
            "team_name": "Anchor Only",
        },
    ]


def _base_fixtures():
    """Return the standard fixtures list used by the tests.

    Args:
        Nothing.

    Returns:
        Fixture dicts for the debut page (tracked event region china),
        the new @predebut page (unknown event, starters region), the
        no-roster page, the continue page and a page with history.

    Raises:
        Nothing.
    """
    return [
        _fixture("f1", "VCT 2027: China Kickoff", "77777", "Debut"),
        _fixture("f2", "Mystery Cup", "1001", "Split"),
        _fixture("f3", "Mystery Cup", "77778", "Anchor"),
        _fixture("f4", "Mystery Cup", "999", "Continue"),
        _fixture("f5", "Mystery Cup", "c1", "Has History"),
    ]


def _base_events():
    """Return the tracked events list used by the tests.

    Args:
        Nothing.

    Returns:
        One league event entry.

    Raises:
        Nothing.
    """
    return [
        {
            "name": "VCT 2027: China Kickoff",
            "region": "china",
        }
    ]


def test_build_cold_start_priors_end_to_end_shape(tmp_path, monkeypatch):
    # Full synthetic run: artifact shape, sorting, counts, region
    # precedence, pre-debut decisions, anchor-only no-roster and
    # fixture-cold detection (history and continue pages skipped).
    setup = _setup(
        tmp_path, monkeypatch,
        fixtures=_base_fixtures(),
        pre_debut=_base_pre_debut(),
        events=_base_events(),
    )
    rc = bcp.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--tracked-events", str(tmp_path / "tracked_events.json"),
            "--as-of", AS_OF,
        ]
    )
    assert rc == 0
    out = setup["out_path"]
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["dataset_version"] == "world"
    assert payload["as_of"] == AS_OF
    assert payload["prior_from"] == dsp.COLD_START_PRIOR_FROM
    assert payload["dataset_max_date"] == "2026-08-06T10:00:00"
    assert payload["tier2_built_at"] is None
    assert isinstance(payload["params"]["ascension_2025_event_ids"], list)
    assert payload["params"]["activity_anchor"] == "region_last_map"
    keys = [entry["key"] for entry in payload["entries"]]
    assert keys == sorted(keys)
    by_key = {entry["key"]: entry for entry in payload["entries"]}
    # In-corpus equals in_corpus_initial_ratings.
    expected_in = dsp.in_corpus_initial_ratings(
        setup["matches"], setup["maps"], setup["pms"],
        lambda: setup["compact"],
    )
    got_in = {
        key: entry["prior"]
        for key, entry in by_key.items()
        if entry["kind"] == "in_corpus"
    }
    assert got_in == expected_in
    assert set(expected_in) == {"n1", "k9@split", "late1"}
    # Fixture-cold detection: 77777, 1001@predebut, 77778 only.
    cold = {
        key: entry
        for key, entry in by_key.items()
        if entry["kind"] == "fixture_cold"
    }
    assert set(cold) == {"77777", "1001@predebut", "77778"}
    assert "c1" not in by_key and "999" not in by_key
    debut = cold["77777"]
    assert debut["page_id"] == "77777"
    assert debut["pre_debut_decision"] == "debut"
    assert debut["region"] == "china"
    assert debut["region_source"] == "fixture_event"
    new_entry = cold["1001@predebut"]
    assert new_entry["page_id"] == "1001"
    assert new_entry["pre_debut_decision"] == "new"
    assert new_entry["region"] == "emea"
    assert new_entry["region_source"] == "starters"
    anchor_only = cold["77778"]
    assert anchor_only["region"] is None
    assert anchor_only["region_source"] is None
    assert anchor_only["n_valued"] == 0
    assert anchor_only["raw_mean"] is None
    assert anchor_only["weight"] == 0.0
    assert anchor_only["prior"] == anchor_only["anchor"]
    assert payload["counts"] == {
        "in_corpus": 3,
        "fixture_cold": 3,
        "fixture_cold_with_roster": 2,
        "fixture_cold_anchor_only": 1,
    }
    entry_keys = {
        "key", "kind", "team_name", "page_id",
        "pre_debut_decision", "region", "region_source", "as_of",
        "region_mean", "cohort_gap", "anchor", "n_valued", "raw_mean",
        "weight", "prior", "starters",
    }
    for entry in payload["entries"]:
        assert set(entry) == entry_keys
    for starter in debut["starters"]:
        assert set(starter) == {
            "player_id", "source", "team_id", "team_region", "value",
        }


def test_stale_out_deleted_first_and_failure_leaves_no_file(
    tmp_path, monkeypatch
):
    # Pre-existing --out is deleted before loading; a forced failure
    # (in-corpus/fixture-cold overlap) leaves no artifact.
    extra_match = {
        "match_id": "m77777", "date": "2026-08-05T10:00:00",
        "team1_id": "77777", "team2_id": "c3",
        "team1_name": "New One", "team2_name": "Team C3",
        "status": "completed", "region": "emea",
    }
    setup = _setup(
        tmp_path, monkeypatch,
        fixtures=[_fixture("f1", "Mystery Cup", "77777", "New One")],
        pre_debut=[],
        events=[],
        as_of="2026-07-01T00:00:00",
        matches_extra=[extra_match],
    )
    setup["out_path"].write_text("stale", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        bcp.main(
            [
                "--version", "world",
                "--output-dir", str(tmp_path),
                "--tracked-events",
                str(tmp_path / "tracked_events.json"),
                "--as-of", "2026-07-01T00:00:00",
            ]
        )
    assert not setup["out_path"].exists()


def test_non_model_form_version_exits_zero_without_artifact(
    tmp_path, monkeypatch
):
    # No model_form.json: INFO, exit 0, no artifact (stale deleted).
    setup = _setup(
        tmp_path, monkeypatch,
        fixtures=_base_fixtures(),
        pre_debut=_base_pre_debut(),
        events=_base_events(),
        model_form=False,
    )
    setup["out_path"].write_text("stale", encoding="utf-8")
    rc = bcp.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--as-of", AS_OF,
        ]
    )
    assert rc == 0
    assert not setup["out_path"].exists()


def test_out_model_json_rejected_by_parser(tmp_path):
    # A --out path ending in _model.json is a parser error (exit 2).
    with pytest.raises(SystemExit) as excinfo:
        bcp.main(
            [
                "--version", "world",
                "--output-dir", str(tmp_path),
                "--out", str(tmp_path / "x_model.json"),
            ]
        )
    assert excinfo.value.code == 2


def test_missing_fixtures_and_pre_debut_still_exit_zero(
    tmp_path, monkeypatch
):
    # Missing fixtures -> no fixture pages; missing pre-debut -> the
    # fixture page gets an anchor-only prior without a split.
    setup = _setup(
        tmp_path, monkeypatch,
        fixtures=None,
        pre_debut=None,
        events=_base_events(),
    )
    rc = bcp.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path),
            "--tracked-events", str(tmp_path / "tracked_events.json"),
            "--as-of", AS_OF,
        ]
    )
    assert rc == 0
    payload = json.loads(
        setup["out_path"].read_text(encoding="utf-8")
    )
    assert payload["counts"]["fixture_cold"] == 0
    assert payload["counts"]["in_corpus"] == 3

    # Missing pre-debut but a fixture present: anchor-only cold prior.
    tmp2 = tmp_path / "second"
    setup2 = _setup(
        tmp2, monkeypatch,
        fixtures=[_fixture("f1", "Mystery Cup", "77777", "Debut")],
        pre_debut=None,
        events=_base_events(),
    )
    rc2 = bcp.main(
        [
            "--version", "world",
            "--output-dir", str(tmp2),
            "--tracked-events", str(tmp2 / "tracked_events.json"),
            "--as-of", AS_OF,
        ]
    )
    assert rc2 == 0
    payload2 = json.loads(
        setup2["out_path"].read_text(encoding="utf-8")
    )
    cold = [
        entry for entry in payload2["entries"]
        if entry["kind"] == "fixture_cold"
    ]
    assert len(cold) == 1
    assert cold[0]["key"] == "77777"
    assert cold[0]["n_valued"] == 0
    assert cold[0]["prior"] == cold[0]["anchor"]


def test_fixture_cold_as_of_strictness(tmp_path, monkeypatch):
    # Adding match/map/appearance rows dated exactly at --as-of for a
    # fixture-cold page changes nothing about its prior.
    strict_as_of = "2026-06-30T00:00:00"
    base_setup = _setup(
        tmp_path / "base", monkeypatch,
        fixtures=[_fixture("f1", "Mystery Cup", "77777", "Debut")],
        pre_debut=_base_pre_debut(),
        events=[],
        as_of=strict_as_of,
    )
    assert bcp.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path / "base"),
            "--tracked-events",
            str(tmp_path / "base" / "tracked_events.json"),
            "--as-of", strict_as_of,
        ]
    ) == 0
    base_payload = json.loads(
        base_setup["out_path"].read_text(encoding="utf-8")
    )
    base_prior = {
        e["key"]: e["prior"] for e in base_payload["entries"]
    }["77777"]
    extra_match = {
        "match_id": "m_late", "date": strict_as_of,
        "team1_id": "77777", "team2_id": "c1",
        "team1_name": "Debut", "team2_name": "Team C1",
        "status": "completed", "region": "emea",
    }
    extra_map = {
        "match_id": "m_late", "map_index": 0,
        "team1_score": 13, "team2_score": 8, "winner": "77777",
    }
    extra_pms = {
        "match_id": "m_late", "map_index": 0, "player_id": "p1",
        "team_name": "Debut",
    }
    late_setup = _setup(
        tmp_path / "late", monkeypatch,
        fixtures=[_fixture("f1", "Mystery Cup", "77777", "Debut")],
        pre_debut=_base_pre_debut(),
        events=[],
        as_of=strict_as_of,
        matches_extra=[extra_match],
        maps_extra=[extra_map],
        pms_extra=[extra_pms],
    )
    assert bcp.main(
        [
            "--version", "world",
            "--output-dir", str(tmp_path / "late"),
            "--tracked-events",
            str(tmp_path / "late" / "tracked_events.json"),
            "--as-of", strict_as_of,
        ]
    ) == 0
    late_payload = json.loads(
        late_setup["out_path"].read_text(encoding="utf-8")
    )
    late = {
        e["key"]: e for e in late_payload["entries"]
        if e["kind"] == "fixture_cold"
    }
    assert "77777" in late
    assert late["77777"]["prior"] == pytest.approx(base_prior)
