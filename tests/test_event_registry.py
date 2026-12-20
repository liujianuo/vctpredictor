"""Tests for the event discovery policy loader (roadmap P36).

Every test is offline. Validation-rule tests write a mutated copy of
the committed ``event_discovery.json`` to ``tmp_path`` and assert the
loader raises :class:`EventRegistryError` naming the file path.
"""

import copy
import json
from pathlib import Path

import pytest

from drivers import event_registry as er

_REPO_ROOT = Path(__file__).resolve().parents[1]
_COMMITTED = _REPO_ROOT / "event_discovery.json"


def _committed_raw() -> dict:
    """Return a fresh parsed copy of the committed policy JSON.

    Args:
        Nothing.

    Returns:
        The parsed policy JSON as a nested dict.

    Raises:
        OSError: If the committed policy file cannot be read.
        json.JSONDecodeError: If it is not valid JSON.
    """
    return json.loads(_COMMITTED.read_text(encoding="utf-8"))


def _write_raw(tmp_path: Path, raw) -> Path:
    """Write ``raw`` as JSON to ``tmp_path/event_discovery.json``.

    Args:
        tmp_path: The pytest temporary directory.
        raw: The JSON-serialisable object to write.

    Returns:
        The path of the written file.

    Raises:
        OSError: If the file cannot be written.
    """
    path = tmp_path / "event_discovery.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _write_and_load_error(tmp_path: Path, raw) -> er.EventRegistryError:
    """Write a mutated policy and return the loader's error.

    Args:
        tmp_path: The pytest temporary directory.
        raw: The mutated policy object.

    Returns:
        The raised :class:`EventRegistryError`.

    Raises:
        AssertionError: If the loader does not raise.
    """
    path = _write_raw(tmp_path, raw)
    with pytest.raises(er.EventRegistryError) as excinfo:
        er.load_policy(path)
    assert str(path) in str(excinfo.value)
    return excinfo.value


def _fresh() -> dict:
    """Return a fresh, mutable copy of the committed policy.

    Args:
        Nothing.

    Returns:
        A deep copy of the committed policy dict.

    Raises:
        Nothing expected; propagates :func:`_committed_raw` errors.
    """
    return copy.deepcopy(_committed_raw())


def test_committed_policy_loads():
    # The committed file loads with the expected rules, pinned events
    # and v1 region selection.
    policy = er.load_policy()
    assert policy.min_season == 2027
    assert policy.hub_url_template == "https://www.vlr.gg/vct-{season}"
    assert len(policy.rules) == 3
    assert policy.versions == {
        "v1": ("emea",),
        "world": (
            "emea", "americas", "pacific", "china", "international",
        ),
        "site": (
            "emea", "americas", "pacific", "china", "international",
        ),
    }
    assert [event.id for event in policy.pinned] == [2863, 2976]
    assert policy.deny_ids == ()
    assert policy.allow_ids == ()


def test_site_regions_subset_of_world():
    # The live site shows only regions the world model knows about.
    policy = er.load_policy()
    assert set(policy.versions["site"]) <= set(policy.versions["world"])


def test_schema_version_must_be_1(tmp_path):
    # Any schema_version other than 1 is rejected.
    raw = _fresh()
    raw["schema_version"] = 2
    _write_and_load_error(tmp_path, raw)


def test_min_season_must_be_int_2024_or_later(tmp_path):
    # min_season rejects non-ints, bools and years below 2024.
    raw = _fresh()
    raw["min_season"] = "2027"
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["min_season"] = True
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["min_season"] = 2023
    _write_and_load_error(tmp_path, raw)


def test_hub_url_template_requires_season_placeholder(tmp_path):
    # A template without {season} is rejected.
    raw = _fresh()
    raw["hub_url_template"] = "https://www.vlr.gg/vct"
    _write_and_load_error(tmp_path, raw)


def test_hub_url_template_must_be_vlr(tmp_path):
    # A template pointing at another host is rejected.
    raw = _fresh()
    raw["hub_url_template"] = "https://example.com/vct-{season}"
    _write_and_load_error(tmp_path, raw)


def test_rule_pattern_must_compile(tmp_path):
    # A regex that fails to compile is rejected.
    raw = _fresh()
    raw["rules"][0]["pattern"] = "^VCT {season}: (unclosed$"
    _write_and_load_error(tmp_path, raw)


def test_rule_pattern_must_be_anchored(tmp_path):
    # A pattern without ^ and $ is rejected.
    raw = _fresh()
    raw["rules"][0]["pattern"] = "VCT {season}: EMEA Kickoff"
    _write_and_load_error(tmp_path, raw)


def test_rule_region_and_region_map_are_exclusive(tmp_path):
    # Setting both region and region_map is rejected.
    raw = _fresh()
    raw["rules"][0]["region"] = "emea"
    _write_and_load_error(tmp_path, raw)


def test_rule_requires_region_or_region_map(tmp_path):
    # A rule with neither region nor region_map is rejected.
    raw = _fresh()
    raw["rules"][1].pop("region")
    _write_and_load_error(tmp_path, raw)


def test_rule_region_map_requires_named_group(tmp_path):
    # region_map without a (?P<region>...) group is rejected.
    raw = _fresh()
    raw["rules"][1].pop("region")
    raw["rules"][1]["region_map"] = {"EMEA": "emea"}
    raw["rules"][1]["pattern"] = "^Valorant Masters .* {season}$"
    _write_and_load_error(tmp_path, raw)


def test_rule_fixed_region_pattern_may_not_have_group(tmp_path):
    # A fixed-region rule whose pattern captures region is rejected.
    raw = _fresh()
    raw["rules"][0].pop("region_map")
    raw["rules"][0]["region"] = "emea"
    _write_and_load_error(tmp_path, raw)


def test_rule_regions_must_be_scope_regions(tmp_path):
    # Both fixed regions and region_map values must be SCOPE_REGIONS.
    raw = _fresh()
    raw["rules"][1]["region"] = "mars"
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["rules"][0]["region_map"]["EMEA"] = "mars"
    _write_and_load_error(tmp_path, raw)


def test_rule_kind_must_be_allowed(tmp_path):
    # A kind outside the allowed set is rejected.
    raw = _fresh()
    raw["rules"][1]["kind"] = "cup"
    _write_and_load_error(tmp_path, raw)


def test_ids_must_be_positive_ints_without_bools(tmp_path):
    # Pinned, allow and deny ids reject zero, strings and booleans.
    raw = _fresh()
    raw["pinned"][0]["id"] = 0
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["allow_ids"].append({"id": True, "region": "emea", "kind": "other"})
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["deny_ids"].append("12")
    _write_and_load_error(tmp_path, raw)


def test_duplicate_ids_across_pinned_and_allow_rejected(tmp_path):
    # An allow id that is already pinned (or duplicated) is rejected.
    raw = _fresh()
    allow = {"id": 2863, "region": "emea", "kind": "regional"}
    raw["allow_ids"].append(allow)
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["allow_ids"].append(allow)
    raw["allow_ids"].append(dict(allow))
    _write_and_load_error(tmp_path, raw)


def test_deny_id_may_not_be_pinned(tmp_path):
    # A deny id that is also pinned is rejected.
    raw = _fresh()
    raw["deny_ids"].append(2863)
    _write_and_load_error(tmp_path, raw)


def test_pinned_slug_format(tmp_path):
    # A pinned slug outside ^[a-z0-9-]+$ is rejected.
    raw = _fresh()
    raw["pinned"][0]["slug"] = "VCT_2026_EMEA"
    _write_and_load_error(tmp_path, raw)


def test_versions_must_be_non_empty(tmp_path):
    # An empty versions mapping is rejected.
    raw = _fresh()
    raw["versions"] = {}
    _write_and_load_error(tmp_path, raw)


def test_versions_regions_must_be_non_empty_scope_regions(tmp_path):
    # Version regions must be a non-empty list of SCOPE_REGIONS.
    raw = _fresh()
    raw["versions"]["v1"]["regions"] = []
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["versions"]["v1"]["regions"] = ["mars"]
    _write_and_load_error(tmp_path, raw)


def test_unknown_top_level_key_rejected(tmp_path):
    # An unknown top-level key is rejected.
    raw = _fresh()
    raw["extra"] = 1
    _write_and_load_error(tmp_path, raw)


def test_missing_key_rejected(tmp_path):
    # A missing required top-level key is rejected.
    raw = _fresh()
    raw.pop("deny_ids")
    _write_and_load_error(tmp_path, raw)


def test_missing_file_and_bad_json_rejected(tmp_path):
    # A missing file and malformed JSON both raise with the path.
    missing = tmp_path / "nope.json"
    with pytest.raises(er.EventRegistryError) as excinfo:
        er.load_policy(missing)
    assert str(missing) in str(excinfo.value)
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(er.EventRegistryError) as excinfo:
        er.load_policy(bad)
    assert str(bad) in str(excinfo.value)


# --------------------------------------------------------------------------
# Registry model, classification, merge, write and selection
# --------------------------------------------------------------------------

_HUB = Path(__file__).resolve().parent / "fixtures" / (
    "vlr_season_hub_2027.html"
)


def _hub_cards():
    """Parse the recorded 2027 hub fixture into event cards.

    Args:
        Nothing.

    Returns:
        The list of parsed :class:`scraper.events.EventCard` records.

    Raises:
        OSError: If the fixture cannot be read.
    """
    from scraper import events as scraper_events

    return scraper_events.parse_season_event_cards(
        _HUB.read_text(encoding="utf-8")
    )


def _tracked(event_id, *, season=2027, status="upcoming",
             source="discovered", region="emea", kind="regional",
             slug=None, name=None):
    """Build a :class:`TrackedEvent` for merge/selection tests.

    Args:
        event_id: The numeric event id.
        season: The VCT season year.
        status: The event status string or ``None``.
        source: The event source tag.
        region: The event region.
        kind: The event kind.
        slug: Optional slug override (defaults to ``f"event-{id}"``).
        name: Optional display name override.

    Returns:
        A :class:`TrackedEvent` with the given fields.

    Raises:
        Nothing.
    """
    return er.TrackedEvent(
        id=event_id,
        slug=slug or f"event-{event_id}",
        name=name or f"Event {event_id}",
        region=region,
        kind=kind,
        season=season,
        status=status,
        source=source,
    )


def test_classify_2027_hub_tracks_only_expected_events():
    # With the committed policy the 2027 hub tracks the four Kickoff
    # events, both Masters and Champions, and nothing else.
    policy = er.load_policy()
    classified = {}
    for card in _hub_cards():
        event = er.classify_card(card, policy, 2027)
        if event is not None:
            classified[event.id] = (event.region, event.kind, event.source)
    assert classified == {
        3176: ("emea", "regional", "discovered"),
        3178: ("americas", "regional", "discovered"),
        3181: ("pacific", "regional", "discovered"),
        3182: ("china", "regional", "discovered"),
        3161: ("international", "masters", "discovered"),
        3162: ("international", "masters", "discovered"),
        3163: ("international", "champions", "discovered"),
    }


def test_classify_skips_junk_and_unclassified_cups():
    # Qualifier junk and 2026 events are not tracked; VCT 2027-prefixed
    # untracked cards (qualifiers, Pacific Cups) are reported as
    # unclassified, while non-VCT-looking titles are not.
    policy = er.load_policy()
    cards = {card.id: card for card in _hub_cards()}
    for event_id in (3233, 3236, 3219, 3166):
        assert er.classify_card(cards[event_id], policy, 2027) is None
    for event_id in (3192, 3193, 3233, 3236):
        assert er.is_unclassified(cards[event_id], 2027, policy)
    for event_id in (3219, 3166):
        assert not er.is_unclassified(cards[event_id], 2027, policy)


def test_deny_id_always_wins(tmp_path):
    # A denied id is untracked even if a rule would match it.
    policy = er.load_policy()
    card = next(c for c in _hub_cards() if c.id == 3176)
    assert er.classify_card(card, policy, 2027) is not None
    raw = _fresh()
    raw["deny_ids"].append(3176)
    denied = er.load_policy(_write_raw(tmp_path, raw))
    assert er.classify_card(card, denied, 2027) is None
    assert not er.is_unclassified(card, 2027, denied)


def test_allow_id_tracks_card_with_override(tmp_path):
    # An allow_ids entry tracks an otherwise-unmatched card with the
    # policy's region and kind.
    card = next(c for c in _hub_cards() if c.id == 3192)
    raw = _fresh()
    raw["allow_ids"].append(
        {"id": 3192, "region": "pacific", "kind": "other"}
    )
    allow_policy = er.load_policy(_write_raw(tmp_path, raw))
    event = er.classify_card(card, allow_policy, 2027)
    assert event is not None
    assert event.id == 3192
    assert event.region == "pacific"
    assert event.kind == "other"
    assert event.source == "allow_id"
    assert event.name == card.title
    assert not er.is_unclassified(card, 2027, allow_policy)


def test_tracked_event_url_shapes_match_legacy_config():
    # completed_url/upcoming_url reproduce the exact config.json shape.
    from utils import config

    event = _tracked(
        2976,
        season=2026,
        slug="vct-2026-emea-stage-2",
        status="completed",
        source="pinned",
    )
    assert event.completed_url() in config.ACTIVE.event_urls
    assert event.upcoming_url() in config.ACTIVE.fixture_event_urls


def test_merge_deny_keeps_absent_updates_status_and_forces_pinned(
    tmp_path,
):
    # Deny removes a tracked id; an absent id stays; a discovered entry
    # updates status/name; pinned overrides a same-id discovered entry;
    # output is sorted by (season, id).
    policy = er.load_policy()
    existing = [
        _tracked(10, season=2027, status="upcoming"),
        _tracked(11, season=2027, status="upcoming"),
        _tracked(2863, season=2026, status="upcoming"),
    ]
    discovered = [
        _tracked(11, season=2027, status="completed", name="Renamed"),
        _tracked(12, season=2027, status="upcoming"),
    ]
    merged = er.merge_registry(existing, discovered, policy)
    by_id = {event.id: event for event in merged}
    assert 10 in by_id
    assert by_id[11].status == "completed"
    assert by_id[11].name == "Renamed"
    assert by_id[12].source == "discovered"
    pinned_2863 = by_id[2863]
    assert pinned_2863.source == "pinned"
    assert pinned_2863.status == "completed"
    assert pinned_2863.name == "VCT 2026: EMEA Stage 1"
    assert [event.id for event in merged] == [2863, 2976, 10, 11, 12]

    raw = _fresh()
    raw["deny_ids"].append(10)
    deny_policy = er.load_policy(_write_raw(tmp_path, raw))
    merged2 = er.merge_registry(existing, discovered, deny_policy)
    assert 10 not in {event.id for event in merged2}


def test_write_registry_twice_is_idempotent(tmp_path):
    # The first write changes the file; the second returns False and
    # leaves the bytes identical.
    path = tmp_path / "tracked.json"
    events = [
        _tracked(12, season=2027),
        _tracked(2863, season=2026, status="completed", source="pinned"),
    ]
    assert er.write_registry_if_changed(path, events) is True
    first = path.read_bytes()
    assert er.write_registry_if_changed(path, events) is False
    assert path.read_bytes() == first
    loaded = er.load_registry(path)
    assert [event.id for event in loaded] == [2863, 12]


def test_registry_to_json_is_deterministic_and_timestamp_free():
    # Sorted output, sorted keys and no timestamp fields.
    events = [_tracked(2, season=2027), _tracked(1, season=2026)]
    text = er.registry_to_json(events)
    assert text == er.registry_to_json(list(reversed(events)))
    payload = json.loads(text)
    assert payload["schema_version"] == 1
    assert [event["id"] for event in payload["events"]] == [1, 2]
    names = set(payload["events"][0])
    assert names == {
        "id", "slug", "name", "region", "kind", "season", "status",
        "source",
    }
    assert "generated_at" not in text
    assert "last_seen" not in text


def test_load_registry_validates_fields_and_duplicates(tmp_path):
    # Invalid fields and duplicate ids raise EventRegistryError with the
    # file path.
    path = tmp_path / "tracked.json"
    good = {
        "id": 1,
        "slug": "event-1",
        "name": "Event 1",
        "region": "emea",
        "kind": "regional",
        "season": 2027,
        "status": "upcoming",
        "source": "discovered",
    }
    cases = [
        {**good, "region": "mars"},
        {**good, "source": "manual"},
        {**good, "status": "cancelled"},
        {**good, "id": True},
        {**good, "unknown": 1},
    ]
    for event in cases:
        path.write_text(
            json.dumps({"schema_version": 1, "events": [event]}),
            encoding="utf-8",
        )
        with pytest.raises(er.EventRegistryError) as excinfo:
            er.load_registry(path)
        assert str(path) in str(excinfo.value)
    dup = {"schema_version": 1, "events": [good, good]}
    path.write_text(json.dumps(dup), encoding="utf-8")
    with pytest.raises(er.EventRegistryError):
        er.load_registry(path)


def test_select_events_filters_by_version_and_rejects_unknown():
    # v1 keeps only EMEA events; an unknown version raises.
    policy = er.load_policy()
    events = [
        _tracked(1, region="emea", status="completed"),
        _tracked(2, region="international", status="upcoming"),
        _tracked(3, region="emea", status="upcoming"),
    ]
    selected = er.select_events(events, policy, "v1")
    assert [event.id for event in selected] == [1, 3]
    with pytest.raises(er.EventRegistryError):
        er.select_events(events, policy, "v9")


def test_scrape_url_helpers_filter_by_status():
    # Completed URLs skip upcoming events; fixture URLs skip completed
    # events; both preserve order.
    events = [
        _tracked(1, status="completed"),
        _tracked(2, status="upcoming"),
        _tracked(3, status="ongoing"),
        _tracked(4, status=None),
    ]
    completed = er.completed_scrape_urls(events)
    assert [url.split("/")[5] for url in completed] == ["1", "3", "4"]
    fixtures = er.fixture_scrape_urls(events)
    assert [url.split("/")[5] for url in fixtures] == ["2", "3", "4"]
    assert all("?group=completed" in url for url in completed)
    assert all("?group=upcoming" in url for url in fixtures)


def test_committed_registry_contents():
    # The committed registry has the two pinned 2026 events and the
    # seven discovered 2027 events, sorted by (season, id).
    events = er.load_registry()
    assert len(events) == 9
    assert [event.id for event in events] == [
        2863, 2976, 3161, 3162, 3163, 3176, 3178, 3181, 3182,
    ]
    pinned = [event for event in events if event.source == "pinned"]
    discovered = [
        event for event in events if event.source == "discovered"
    ]
    assert [event.id for event in pinned] == [2863, 2976]
    assert len(discovered) == 7


def test_v1_completed_urls_match_legacy_config():
    # v1 selected completed-scrape URLs equal today's config
    # event_urls as a set, so v1 data stays byte-identical.
    from utils import config

    selected = er.select_events(
        er.load_registry(), er.load_policy(), "v1"
    )
    urls = set(er.completed_scrape_urls(selected))
    assert urls == set(config.ACTIVE.event_urls)


def test_v1_fixture_urls_bootstrap():
    # v1 fixture URLs bootstrap to just the 2027 EMEA Kickoff.
    selected = er.select_events(
        er.load_registry(), er.load_policy(), "v1"
    )
    urls = er.fixture_scrape_urls(selected)
    kickoff = next(e for e in selected if e.id == 3176)
    assert urls == (kickoff.upcoming_url(),)


def test_scope_members_world_committed_config():
    # The world scope has the 11 seed events first (required, cached
    # listings) followed by the 7 registry 2027 events (not required,
    # upcoming so not scraped). The pinned 2863/2976 are de-duplicated.
    from utils import config

    scope = config.load_config().event_scopes["world"]
    members = er.scope_members(
        scope, er.load_registry(), er.load_policy()
    )
    seed_ids = [e.id for e in scope.events]
    assert [m.id for m in members[:11]] == seed_ids
    assert all(m.required for m in members[:11])
    assert all(not m.refresh_listing for m in members[:11])
    assert all(m.scrape for m in members[:11])
    registry_2027 = [m for m in members[11:]]
    assert len(registry_2027) == 7
    assert 2863 not in [m.id for m in registry_2027]
    assert 2976 not in [m.id for m in registry_2027]
    assert all(not m.required for m in registry_2027)
    assert all(m.refresh_listing for m in registry_2027)
    assert all(not m.scrape for m in registry_2027)
    assert all(m.region for m in members)


def test_scope_members_registry_event_status():
    # An ongoing 2027 event is scraped but not required; a completed
    # one becomes required.
    from dataclasses import replace

    from utils import config

    scope = config.load_config().event_scopes["world"]
    registry = er.load_registry()
    policy = er.load_policy()
    idx = next(i for i, e in enumerate(registry) if e.id == 3176)
    ongoing = list(registry)
    ongoing[idx] = replace(registry[idx], status="ongoing")
    members = er.scope_members(scope, tuple(ongoing), policy)
    member = next(m for m in members if m.id == 3176)
    assert member.scrape is True
    assert member.required is False
    assert member.refresh_listing is True
    completed = list(registry)
    completed[idx] = replace(registry[idx], status="completed")
    members = er.scope_members(scope, tuple(completed), policy)
    member = next(m for m in members if m.id == 3176)
    assert member.required is True
    assert member.scrape is True


def test_scope_members_unknown_version_raises():
    # An unknown tracked_events_version raises via select_events.
    from dataclasses import replace

    from utils import config

    scope = replace(
        config.load_config().event_scopes["world"],
        tracked_events_version="nope",
    )
    with pytest.raises(er.EventRegistryError):
        er.scope_members(scope, er.load_registry(), er.load_policy())


def test_scope_members_seed_only_scope():
    # A scope without tracked_events_version returns seed members only.
    from utils import config

    scope = config.load_config().event_scopes["world2026"]
    members = er.scope_members(
        scope, er.load_registry(), er.load_policy()
    )
    assert [m.id for m in members] == [e.id for e in scope.events]
    assert all(m.required for m in members)
    assert all(not m.refresh_listing for m in members)
    assert all(m.scrape for m in members)
