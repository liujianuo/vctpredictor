"""Tests for the presentation event index and home window (P41a, v6).

Pure in-memory tests for :mod:`presentation.events`: event keys,
catalog merging and fail-soft registry loading, name inference, D4
status rules, D5 dates/order, the D6 home window and fallback, and
:func:`presentation.events.apply_event_index`.
"""

import copy
import hashlib
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from presentation import events

REPO_ROOT = Path(__file__).resolve().parent.parent
G = "2026-09-01T00:00:00"
G_DT = datetime.fromisoformat(G)


def _fixture(match_id, event, scheduled_at, **extra):
    """Build a minimal fixture dict for event-index tests.

    Args:
        match_id: The fixture match id.
        event: The event display string.
        scheduled_at: The scheduled_at string.
        **extra: Additional keys merged into the dict.

    Returns:
        A minimal fixture dict carrying the identity fields.

    Raises:
        Nothing.
    """
    record = {
        "match_id": match_id,
        "event": event,
        "scheduled_at": scheduled_at,
    }
    record.update(extra)
    return record


def _result(match_id, event, scheduled_at, **extra):
    """Build a minimal completed-result dict for event-index tests.

    Args:
        match_id: The result match id.
        event: The event display string.
        scheduled_at: The scheduled_at string.
        **extra: Additional keys merged into the dict.

    Returns:
        A minimal result dict carrying the identity fields.

    Raises:
        Nothing.
    """
    record = {
        "match_id": match_id,
        "event": event,
        "scheduled_at": scheduled_at,
    }
    record.update(extra)
    return record


def _meta(
    event_id,
    name,
    kind=None,
    region=None,
    season=None,
    tracked_status=None,
    source="registry",
):
    """Build an ``EventMeta`` for tests.

    Args:
        event_id: The VLR event id.
        name: The event name.
        kind: Optional kind.
        region: Optional region.
        season: Optional season.
        tracked_status: Optional tracked status.
        source: The metadata source.

    Returns:
        The :class:`presentation.events.EventMeta`.

    Raises:
        Nothing.
    """
    return events.EventMeta(
        event_id=event_id,
        name=name,
        kind=kind,
        region=region,
        season=season,
        tracked_status=tracked_status,
        source=source,
    )


def _write_registry(path, doc):
    """Write a JSON registry file for a test.

    Args:
        path: Destination path.
        doc: The JSON-serialisable document to write.

    Returns:
        None.

    Raises:
        Nothing (the test controls the path and document).
    """
    path.write_text(json.dumps(doc), encoding="utf-8")


# --- keys -------------------------------------------------------------


def test_fallback_event_key_deterministic_and_matches_pattern():
    # fallback_event_key is deterministic, matches KEY_PATTERN and the
    # hash is the first 8 hex chars of sha256 over the normalised name.
    key = events.fallback_event_key("VCT 2026 EMEA — Stage 3")
    assert key == events.fallback_event_key("VCT 2026 EMEA — Stage 3")
    assert events.KEY_PATTERN.match(key)
    digest = hashlib.sha256(
        "VCT 2026 EMEA — Stage 3".encode()
    ).hexdigest()[:8]
    assert key == f"n-vct-2026-emea-stage-3-{digest}"


def test_fallback_event_key_differs_for_same_slug_different_name():
    # Two names with the same slug but different characters get
    # different hashes, hence different keys.
    key_a = events.fallback_event_key("VCT 2026 EMEA — Stage 3")
    key_b = events.fallback_event_key("VCT 2026: EMEA Stage 3")
    assert key_a != key_b
    assert key_a.startswith("n-vct-2026-emea-stage-3-")
    assert key_b.startswith("n-vct-2026-emea-stage-3-")


def test_fallback_event_key_non_ascii_folds_to_ascii_slug():
    # Non-ASCII names are NFKD-folded to ASCII for the readable slug.
    key = events.fallback_event_key("KRÜ Cup")
    assert events.KEY_PATTERN.match(key)
    assert key.startswith("n-kru-cup-")


def test_fallback_event_key_all_symbols_uses_hash_only():
    # An all-symbol name has an empty slug and yields n-<hash>.
    key = events.fallback_event_key("—")
    assert events.KEY_PATTERN.match(key)
    assert key.startswith("n-")
    assert len(key) == len("n-") + 8
    assert events.fallback_event_key("---") != key


def test_fallback_event_key_long_name_slug_truncated_no_trailing_dash():
    # Long names truncate the slug to <=48 chars with no trailing dash.
    name = " ".join(["Very Long Event Name"] * 10)
    key = events.fallback_event_key(name)
    assert events.KEY_PATTERN.match(key)
    body = key[len("n-"):-len("-") - 8]
    assert len(body) <= 48
    assert not body.endswith("-")


def test_fallback_event_key_whitespace_variants_same_key():
    # Whitespace variants of one name normalise to the same key.
    assert events.fallback_event_key(
        "  VCT   2026 EMEA — Stage 3 "
    ) == events.fallback_event_key("VCT 2026 EMEA — Stage 3")


def test_resolved_key_is_str_event_id():
    # A resolved event's key is str(event_id).
    catalog = events.build_event_catalog(
        [_meta(2766, "Valorant Champions 2026")], []
    )
    fixtures = [
        _fixture("1", "Valorant Champions 2026", G)
    ]
    new_fixtures, _results, summaries, _home, _stats = (
        events.apply_event_index(fixtures, [], generated_at=G, catalog=catalog)
    )
    assert summaries[0]["key"] == "2766"
    assert new_fixtures[0]["event_key"] == "2766"
    assert new_fixtures[0]["event_id"] == 2766


# --- catalog ----------------------------------------------------------


def test_catalog_merge_by_id_registry_wins_scope_fills():
    # A registry entry wins for its fields; a scope entry fills only
    # fields it lacks (here region).
    catalog = events.build_event_catalog(
        [
            _meta(
                9301,
                "VCT 2026 EMEA — Stage 3",
                kind="regional",
                region=None,
                season=2026,
                tracked_status="ongoing",
            )
        ],
        [
            {
                "id": 9301,
                "name": "VCT 2026 EMEA — Stage 3",
                "region": "emea",
            }
        ],
    )
    meta = catalog.lookup("VCT 2026 EMEA — Stage 3")
    assert meta is not None
    assert meta.event_id == 9301
    assert meta.kind == "regional"
    assert meta.region == "emea"
    assert meta.season == 2026
    assert meta.tracked_status == "ongoing"
    assert meta.source == "registry"


def test_catalog_scope_only_event_resolves():
    # A scope-only event (Champions 2026 -> 2766) resolves by name.
    scope = [
        {
            "id": 2766,
            "name": "Valorant Champions 2026",
            "region": "international",
        }
    ]
    catalog = events.build_event_catalog([], scope)
    meta = catalog.lookup("Valorant Champions 2026")
    assert meta is not None
    assert meta.event_id == 2766
    assert meta.region == "international"
    assert meta.source == "scope"
    assert meta.kind is None
    assert meta.tracked_status is None


def test_catalog_lookup_normalises_whitespace():
    # Lookup collapses whitespace before matching.
    catalog = events.build_event_catalog(
        [_meta(3176, "VCT 2027: EMEA Kickoff")], []
    )
    assert catalog.lookup("  VCT   2027: EMEA Kickoff ").event_id == 3176


def test_catalog_name_conflict_warns_and_prefers_registry_id(caplog):
    # One normalised name mapping to two ids warns once and picks the
    # registry-sourced id over a scope-only id.
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        catalog = events.build_event_catalog(
            [_meta(100, "Shared Name")],
            [{"id": 50, "name": "Shared Name", "region": "emea"}],
        )
    assert catalog.lookup("Shared Name").event_id == 100
    warnings = [
        rec for rec in caplog.records if rec.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "multiple ids" in warnings[0].getMessage()


def test_catalog_name_conflict_without_registry_picks_lower_id(caplog):
    # Without a registry-sourced candidate, the lower id wins.
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        catalog = events.build_event_catalog(
            [],
            [
                {"id": 80, "name": "Shared Name", "region": "emea"},
                {"id": 20, "name": "Shared Name", "region": "emea"},
            ],
        )
    assert catalog.lookup("Shared Name").event_id == 20
    assert any(
        rec.levelno == logging.WARNING for rec in caplog.records
    )


def test_catalog_scope_name_also_indexed():
    # The scope name is indexed too even when the registry wins the
    # merged name.
    catalog = events.build_event_catalog(
        [_meta(100, "Registry Name")],
        [{"id": 100, "name": "Scope Name", "region": "emea"}],
    )
    assert catalog.lookup("Registry Name").event_id == 100
    assert catalog.lookup("Scope Name").event_id == 100


def test_empty_catalog_lookup_returns_none():
    # An empty catalog returns None for every lookup.
    catalog = events.EventCatalog.empty()
    assert catalog.lookup("Anything") is None


# --- load_tracked_events fail-soft ------------------------------------


def test_load_tracked_events_missing_file_warns_and_returns_empty(
    tmp_path, caplog
):
    # A missing registry warns once and returns an empty tuple.
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        result = events.load_tracked_events(tmp_path / "missing.json")
    assert result == ()
    assert len(
        [r for r in caplog.records if r.levelno == logging.WARNING]
    ) == 1


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        "[]",
        json.dumps({"schema_version": 2, "events": []}),
        json.dumps({"schema_version": 1, "events": {}}),
        json.dumps({"schema_version": True, "events": []}),
    ],
)
def test_load_tracked_events_invalid_shapes_warn_and_return_empty(
    tmp_path, caplog, payload
):
    # Invalid JSON, wrong top level, wrong schema_version or a
    # non-list events field each log one warning and never raise.
    path = tmp_path / "tracked_events.json"
    path.write_text(payload, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        result = events.load_tracked_events(path)
    assert result == ()
    assert len(
        [r for r in caplog.records if r.levelno == logging.WARNING]
    ) == 1


def test_load_tracked_events_undecodable_bytes_warn_and_return_empty(
    tmp_path, caplog
):
    # Invalid UTF-8 bytes never raise; one warning and an empty tuple.
    path = tmp_path / "tracked_events.json"
    path.write_bytes(b"\xff\xfe")
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        result = events.load_tracked_events(path)
    assert result == ()
    assert len(
        [r for r in caplog.records if r.levelno == logging.WARNING]
    ) == 1


def test_load_tracked_events_truncated_multibyte_returns_empty(
    tmp_path, caplog
):
    # A file cut mid-multibyte-character ("KRÜ") is fail-soft.
    path = tmp_path / "tracked_events.json"
    payload = json.dumps(
        {
            "schema_version": 1,
            "events": [{"id": 1, "name": "KRÜ"}],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    cut = payload.index(b"\xc3\x9c") + 1
    path.write_bytes(payload[:cut])
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        result = events.load_tracked_events(path)
    assert result == ()
    assert len(
        [r for r in caplog.records if r.levelno == logging.WARNING]
    ) == 1


def test_load_tracked_events_skips_invalid_entries_with_one_warning(
    tmp_path, caplog
):
    # Bad ids (0, -1, true, "5") and empty names are skipped with one
    # aggregated warning; a valid entry still loads.
    _write_registry(
        tmp_path / "tracked_events.json",
        {
            "schema_version": 1,
            "events": [
                {"id": 0, "name": "Zero"},
                {"id": -1, "name": "Neg"},
                {"id": True, "name": "Bool"},
                {"id": "5", "name": "StringId"},
                {"id": 10, "name": "   "},
                {"id": 11, "name": "Valid"},
            ],
        },
    )
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        metas = events.load_tracked_events(
            tmp_path / "tracked_events.json"
        )
    assert [m.event_id for m in metas] == [11]
    warnings = [
        r for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "5 invalid" in warnings[0].getMessage()


def test_load_tracked_events_invalid_optional_fields_become_none(
    tmp_path, caplog
):
    # Optional fields with invalid values degrade to None, not skip.
    _write_registry(
        tmp_path / "tracked_events.json",
        {
            "schema_version": 1,
            "events": [
                {
                    "id": 7,
                    "name": "Event Seven",
                    "kind": "invitational",
                    "region": "mars",
                    "season": True,
                    "status": "cancelled",
                }
            ],
        },
    )
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        metas = events.load_tracked_events(
            tmp_path / "tracked_events.json"
        )
    assert len(metas) == 1
    meta = metas[0]
    assert meta.kind is None
    assert meta.region is None
    assert meta.season is None
    assert meta.tracked_status is None
    assert not [
        r for r in caplog.records if r.levelno == logging.WARNING
    ]


def test_committed_tracked_events_loads_without_warnings(caplog):
    # The committed repo registry loads with zero warnings.
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        metas = events.load_tracked_events(
            REPO_ROOT / "tracked_events.json"
        )
    assert metas
    assert not [
        r for r in caplog.records if r.levelno == logging.WARNING
    ]


# --- inference --------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Valorant Champions 2026", "champions"),
        ("Valorant Masters Example 2026", "masters"),
        ("VCT 2027: EMEA Kickoff", "regional"),
        ("VCT 2027: Americas Kickoff", "regional"),
        ("VCT 2027: Pacific Kickoff", "regional"),
        ("VCT 2027: China Kickoff", "regional"),
        ("Golden Event 1", None),
    ],
)
def test_infer_kind(name, expected):
    # kind is inferred from the name by the D1 regexes.
    assert events.infer_kind(name) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Valorant Champions 2026", 2026),
        ("VCT 2027: EMEA Kickoff", 2027),
        ("Golden Event 1", None),
        ("Event 20265", None),
    ],
)
def test_infer_season(name, expected):
    # season is the first standalone 20xx year token, else None.
    assert events.infer_season(name) == expected


def test_inference_applied_when_meta_lacks_fields():
    # A resolved event whose catalog fields are null gets season/kind
    # inferred from the catalog name; region is never inferred.
    catalog = events.build_event_catalog(
        [_meta(2766, "Valorant Champions 2026")], []
    )
    _f, _r, summaries, _h, _s = events.apply_event_index(
        [_fixture("1", "Valorant Champions 2026", G)],
        [],
        generated_at=G,
        catalog=catalog,
    )
    summary = summaries[0]
    assert summary["kind"] == "champions"
    assert summary["season"] == 2026
    assert summary["region"] is None
    assert summary["name"] == "Valorant Champions 2026"


def test_unresolved_event_infers_kind_and_season():
    # An unresolved event's summary name is the normalised record name
    # and kind/season are inferred from it.
    _f, _r, summaries, _h, _s = events.apply_event_index(
        [_fixture("1", "  Valorant   Masters Example 2026 ", G)],
        [],
        generated_at=G,
    )
    summary = summaries[0]
    assert summary["name"] == "Valorant Masters Example 2026"
    assert summary["kind"] == "masters"
    assert summary["season"] == 2026
    assert summary["region"] is None
    assert summary["event_id"] is None


# --- status rules D4 --------------------------------------------------


def _status_of(fixtures, results, catalog=None):
    """Run apply_event_index and return the single event's status.

    Args:
        fixtures: Fixture dicts for the event.
        results: Result dicts for the event.
        catalog: Optional event catalog.

    Returns:
        The single event summary's ``status`` string.

    Raises:
        AssertionError: If the artifact does not list exactly one event.
    """
    _f, _r, summaries, _h, _s = events.apply_event_index(
        fixtures, results, generated_at=G, catalog=catalog
    )
    assert len(summaries) == 1
    return summaries[0]["status"]


def test_status_results_only_untracked_is_completed():
    # Rule 1: no fixtures and no ongoing/upcoming tracked status.
    assert _status_of([], [_result("r1", "Valorant Champions 2026", G)]) \
        == "completed"


def test_status_results_only_with_registry_ongoing_is_current():
    # Rule 2: no fixtures but tracked status ongoing -> current.
    catalog = events.build_event_catalog(
        [_meta(1, "Event", tracked_status="ongoing")], []
    )
    assert _status_of(
        [], [_result("r1", "Event", G)], catalog
    ) == "current"


def test_status_results_only_with_registry_upcoming_is_current():
    # Rule 2 also covers an upcoming registry event with no known
    # fixtures yet (TBD bracket matches).
    catalog = events.build_event_catalog(
        [_meta(1, "Event", tracked_status="upcoming")], []
    )
    assert _status_of([], [_result("r1", "Event", G)], catalog) == "current"


def test_status_fixtures_only_with_results_is_current():
    # Rule 3: any result -> current.
    assert _status_of(
        [_fixture("f1", "Event", "2026-10-01T00:00:00")],
        [_result("r1", "Event", G)],
    ) == "current"


def test_status_fixtures_only_registry_ongoing_is_current():
    # Rule 3 also triggers on tracked_status "ongoing" even when the
    # first fixture is far in the future.
    catalog = events.build_event_catalog(
        [_meta(1, "Event", tracked_status="ongoing")], []
    )
    assert _status_of(
        [_fixture("f1", "Event", "2026-10-01T00:00:00")],
        [],
        catalog,
    ) == "current"


def test_status_registry_completed_but_fixtures_listed_uses_later_rules():
    # A registry "completed" status does not force completed when
    # fixtures are listed; rules 3-5 decide.
    catalog = events.build_event_catalog(
        [_meta(1, "Event", tracked_status="completed")], []
    )
    assert _status_of(
        [_fixture("f1", "Event", "2026-10-01T00:00:00")],
        [],
        catalog,
    ) == "upcoming"


def test_status_first_fixture_exactly_at_imminent_boundary_is_current():
    # Rule 4 boundary: F0 == G + 7 days is current.
    at_boundary = (G_DT + timedelta(days=7)).isoformat()
    assert _status_of(
        [_fixture("f1", "Event", at_boundary)], []
    ) == "current"


def test_status_first_fixture_one_second_after_boundary_is_upcoming():
    # Rule 4 boundary: F0 == G + 7 days + 1 second is upcoming.
    after = (G_DT + timedelta(days=7, seconds=1)).isoformat()
    assert _status_of(
        [_fixture("f1", "Event", after)], []
    ) == "upcoming"


def test_status_fixtures_only_no_parseable_dates_is_upcoming():
    # Rule 5: fixtures with unparseable dates cannot be imminent.
    assert _status_of(
        [_fixture("f1", "Event", "not-a-date")], []
    ) == "upcoming"


# --- home window D6 ---------------------------------------------------


def test_home_window_boundaries_inclusive():
    # G <= scheduled_at <= G + 7 days is in_home_window.
    fixtures = [
        _fixture("f0", "Event", G),
        _fixture("f1", "Event", (G_DT + timedelta(days=7)).isoformat()),
        _fixture(
            "f2",
            "Event",
            (G_DT + timedelta(days=7, seconds=1)).isoformat(),
        ),
        _fixture(
            "f3",
            "Event",
            (G_DT - timedelta(seconds=1)).isoformat(),
        ),
    ]
    new_fixtures, _r, _e, home, _s = events.apply_event_index(
        fixtures, [], generated_at=G
    )
    flags = {f["match_id"]: f["in_home_window"] for f in new_fixtures}
    assert flags == {"f0": True, "f1": True, "f2": False, "f3": False}
    assert home["mode"] == "window"
    assert home["match_ids"] == ["f0", "f1"]


def test_home_window_unparseable_or_aware_excluded_with_warning(caplog):
    # Unparseable and timezone-aware scheduled_at values are false,
    # excluded from candidates, and produce one aggregated warning.
    fixtures = [
        _fixture("f1", "Event", "not-a-date"),
        _fixture("f2", "Event", "2026-09-02T00:00:00+00:00"),
    ]
    with caplog.at_level(logging.WARNING, logger="presentation.events"):
        new_fixtures, _r, _e, home, _s = events.apply_event_index(
            fixtures, [], generated_at=G
        )
    assert [f["in_home_window"] for f in new_fixtures] == [False, False]
    assert home["mode"] == "empty"
    assert home["match_ids"] == []
    warnings = [
        r for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert len(warnings) == 1


def test_home_mode_next_fallback_and_boundary():
    # No fixture in the strict window -> first week from F0; the
    # F0 + 7 days boundary is inclusive.
    f0 = (G_DT + timedelta(days=10)).isoformat()
    at_end = (G_DT + timedelta(days=17)).isoformat()
    after = (G_DT + timedelta(days=17, seconds=1)).isoformat()
    fixtures = [
        _fixture("f1", "Event", f0),
        _fixture("f2", "Event", at_end),
        _fixture("f3", "Event", after),
    ]
    new_fixtures, _r, _e, home, _s = events.apply_event_index(
        fixtures, [], generated_at=G
    )
    assert all(not f["in_home_window"] for f in new_fixtures)
    assert home["mode"] == "next"
    assert home["match_ids"] == ["f1", "f2"]
    assert home["window_start"] == G
    assert home["window_end"] == (G_DT + timedelta(days=7)).isoformat()
    assert home["window_days"] == 7


def test_home_mode_empty_when_no_fixtures_or_only_bad_dates():
    # No fixture at all, or only unparseable fixtures, yields empty.
    _f, _r, _e, home, _s = events.apply_event_index(
        [], [], generated_at=G
    )
    assert home["mode"] == "empty"
    assert home["match_ids"] == []
    _f, _r, _e, home, _s = events.apply_event_index(
        [_fixture("f1", "Event", "bad")], [], generated_at=G
    )
    assert home["mode"] == "empty"


def test_home_match_ids_ordered_by_time_then_id():
    # match_ids are ordered by (scheduled_at, match_id) and unique.
    fixtures = [
        _fixture("b", "Event", "2026-09-02T10:00:00"),
        _fixture("a", "Event", "2026-09-02T10:00:00"),
        _fixture("c", "Event", "2026-09-01T10:00:00"),
    ]
    _f, _r, _e, home, stats = events.apply_event_index(
        fixtures, [], generated_at=G
    )
    assert home["match_ids"] == ["c", "a", "b"]
    assert stats["home_fixtures"] == 3
    assert stats["home_mode"] == "window"


def test_home_mode_next_match_ids_ordered_and_unique():
    # The fallback list is ordered by (scheduled_at, match_id).
    fixtures = [
        _fixture("b", "Event", "2026-09-20T10:00:00"),
        _fixture("a", "Event", "2026-09-20T10:00:00"),
        _fixture("c", "Event", "2026-09-19T10:00:00"),
    ]
    _f, _r, _e, home, _s = events.apply_event_index(
        fixtures, [], generated_at=G
    )
    assert home["mode"] == "next"
    assert home["match_ids"] == ["c", "a", "b"]


# --- dates/order D5 ---------------------------------------------------


def test_event_dates_are_verbatim_strings_including_results():
    # first/last_match_at are the original strings of the min/max
    # parseable record, results included.
    fixtures = [_fixture("f1", "Event", "2026-09-10T10:00:00")]
    results = [
        _result("r1", "Event", "2026-09-20T10:00:00"),
        _result("r2", "Event", "2026-09-05T10:00:00"),
    ]
    _f, _r, summaries, _h, _s = events.apply_event_index(
        fixtures, results, generated_at=G
    )
    summary = summaries[0]
    assert summary["first_match_at"] == "2026-09-05T10:00:00"
    assert summary["last_match_at"] == "2026-09-20T10:00:00"


def test_event_dates_null_when_nothing_parses():
    # Null only when no fixture or result parses.
    _f, _r, summaries, _h, _s = events.apply_event_index(
        [_fixture("f1", "Event", "nope")], [], generated_at=G
    )
    assert summaries[0]["first_match_at"] is None
    assert summaries[0]["last_match_at"] is None


def test_events_order_current_upcoming_completed_and_ties():
    # current -> upcoming -> completed; current/upcoming by
    # first_match_at ascending, completed by last_match_at descending;
    # ties by name then key.
    fixtures = [
        _fixture("f1", "Upcoming Later", "2026-10-01T00:00:00"),
        _fixture("f2", "Upcoming Earlier", "2026-09-20T00:00:00"),
        _fixture("f3", "Current B", "2026-09-03T00:00:00"),
        _fixture("f4", "Current A", "2026-09-03T00:00:00"),
    ]
    results = [
        _result("r1", "Completed Older", "2026-08-01T00:00:00"),
        _result("r2", "Completed Newer", "2026-08-20T00:00:00"),
    ]
    # Current B/A have fixtures so no results -> upcoming unless within
    # imminent days; Sep 3 is within 7 days of Sep 1 -> current.
    _f, _r, summaries, _h, _s = events.apply_event_index(
        fixtures, results, generated_at=G
    )
    names = [s["name"] for s in summaries]
    assert names == [
        "Current A",
        "Current B",
        "Upcoming Earlier",
        "Upcoming Later",
        "Completed Newer",
        "Completed Older",
    ]


# --- apply_event_index ------------------------------------------------


def test_apply_event_index_does_not_mutate_inputs():
    # Input records are not mutated; new dicts are returned.
    fixtures = [_fixture("f1", "Event", G)]
    results = [_result("r1", "Event", "2026-08-20T00:00:00")]
    fixtures_before = copy.deepcopy(fixtures)
    results_before = copy.deepcopy(results)
    events.apply_event_index(fixtures, results, generated_at=G)
    assert fixtures == fixtures_before
    assert results == results_before


def test_apply_event_index_idempotent_and_overwrites_provisional():
    # Re-applying to its own output yields identical results and the
    # provisional keys are overwritten.
    catalog = events.build_event_catalog(
        [_meta(42, "Event", region="emea")], []
    )
    fixtures = [
        _fixture(
            "f1",
            "Event",
            G,
            event_id=None,
            event_key="n-wrong-00000000",
            in_home_window=False,
        )
    ]
    results = [
        _result("r1", "Event", "2026-08-20T00:00:00", event_id=None,
                event_key="n-wrong-00000000")
    ]
    first = events.apply_event_index(
        fixtures, results, generated_at=G, catalog=catalog
    )
    second = events.apply_event_index(
        first[0], first[1], generated_at=G, catalog=catalog
    )
    assert first == second
    assert first[0][0]["event_id"] == 42
    assert first[0][0]["event_key"] == "42"
    assert first[0][0]["in_home_window"] is True


def test_apply_event_index_stats_and_empty_catalog():
    # catalog=None works and stats report the event/home counts.
    fixtures = [_fixture("f1", "Known", G)]
    results = [_result("r1", "Known", "2026-08-01T00:00:00")]
    _f, _r, summaries, home, stats = events.apply_event_index(
        fixtures, results, generated_at=G, catalog=None
    )
    assert summaries[0]["status"] == "current"
    assert stats == {
        "events": 1,
        "current": 1,
        "upcoming": 0,
        "completed": 0,
        "unresolved": 1,
        "home_mode": "window",
        "home_fixtures": 1,
    }
    assert home["mode"] == "window"


def test_apply_event_index_unparseable_generated_at_raises():
    # An unparseable or timezone-aware generated_at is a programming
    # error and raises ValueError.
    with pytest.raises(ValueError, match="generated_at"):
        events.apply_event_index([], [], generated_at="not-a-date")
    with pytest.raises(ValueError, match="timezone-aware"):
        events.apply_event_index(
            [], [], generated_at="2026-09-01T00:00:00+00:00"
        )


def test_live_scenario_mini_artifact():
    # The live scenario (2026-12-21 artifact): three 2027 Kickoffs
    # upcoming, Champions 2026 completed resolved to id 2766, and the
    # home window falls back to the first week of upcoming fixtures.
    registry = [
        _meta(3176, "VCT 2027: EMEA Kickoff", tracked_status="upcoming"),
        _meta(
            3178, "VCT 2027: Americas Kickoff", tracked_status="upcoming"
        ),
        _meta(
            3181, "VCT 2027: Pacific Kickoff", tracked_status="upcoming"
        ),
    ]
    scope = [
        {
            "id": 2766,
            "name": "Valorant Champions 2026",
            "region": "international",
        }
    ]
    catalog = events.build_event_catalog(registry, scope)
    fixtures = [
        _fixture("800951", "VCT 2027: Pacific Kickoff",
                 "2027-01-11T05:00:00"),
        _fixture("800952", "VCT 2027: Pacific Kickoff",
                 "2027-01-11T08:00:00"),
        _fixture("800953", "VCT 2027: Pacific Kickoff",
                 "2027-01-12T05:00:00"),
        _fixture("800954", "VCT 2027: Pacific Kickoff",
                 "2027-01-12T08:00:00"),
        _fixture("801905", "VCT 2027: EMEA Kickoff",
                 "2027-01-14T11:00:00"),
        _fixture("801906", "VCT 2027: EMEA Kickoff",
                 "2027-01-14T14:00:00"),
        _fixture("801939", "VCT 2027: Americas Kickoff",
                 "2027-01-14T15:00:00"),
        _fixture("801940", "VCT 2027: Americas Kickoff",
                 "2027-01-14T18:00:00"),
        _fixture("801907", "VCT 2027: EMEA Kickoff",
                 "2027-01-15T11:00:00"),
        _fixture("801908", "VCT 2027: EMEA Kickoff",
                 "2027-01-15T14:00:00"),
        _fixture("801941", "VCT 2027: Americas Kickoff",
                 "2027-01-15T15:00:00"),
        _fixture("801942", "VCT 2027: Americas Kickoff",
                 "2027-01-15T18:00:00"),
    ]
    results = [
        _result(
            f"r{i}",
            "Valorant Champions 2026",
            f"2026-11-{(i % 28) + 1:02d}T10:00:00",
        )
        for i in range(34)
    ]
    new_fixtures, new_results, summaries, home, stats = (
        events.apply_event_index(
            fixtures,
            results,
            generated_at="2026-12-21T00:17:32",
            catalog=catalog,
        )
    )
    by_key = {s["key"]: s for s in summaries}
    assert by_key["2766"]["status"] == "completed"
    assert by_key["2766"]["event_id"] == 2766
    assert by_key["2766"]["name"] == "Valorant Champions 2026"
    assert by_key["2766"]["n_results"] == 34
    assert by_key["2766"]["n_fixtures"] == 0
    for event_id in ("3176", "3178", "3181"):
        assert by_key[event_id]["status"] == "upcoming"
        assert by_key[event_id]["n_results"] == 0
    assert [s["key"] for s in summaries][-1] == "2766"
    assert home["mode"] == "next"
    assert len(home["match_ids"]) == 12
    assert all(not f["in_home_window"] for f in new_fixtures)
    assert stats["unresolved"] == 0
    assert stats["completed"] == 1
    assert stats["upcoming"] == 3
    assert stats["current"] == 0
    assert all(r["event_id"] == 2766 for r in new_results)
