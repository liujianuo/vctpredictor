"""Policy and registry handling for vlr.gg event discovery (roadmap P36).

Two repo-root JSON files cooperate:

- ``event_discovery.json`` is the human-edited discovery policy: the
  seasons to scan, the hub URL template, allow/deny rules, pinned
  events and per-version region selection.
- ``tracked_events.json`` is the bot-written registry of events being
  tracked. It is committed by the refresh workflow so git history shows
  when each event started being tracked and a cold CI cache can rebuild
  the dataset from it.

This module owns loading and validating both files, classifying hub
cards, merging discovered events into the registry, selecting events
per version and building the scrape URLs. Scraper I/O lives in
``drivers/discover_events.py`` and the scrape drivers.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scraper.events import EventCard, season_hub_url
from scraper.vlr import BASE_URL
from utils.config import SCOPE_REGIONS, EventScope

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = _REPO_ROOT / "event_discovery.json"
DEFAULT_REGISTRY_PATH = _REPO_ROOT / "tracked_events.json"

_KINDS = frozenset({"regional", "masters", "champions", "other"})
_POLICY_KEYS = frozenset(
    {
        "schema_version",
        "min_season",
        "hub_url_template",
        "rules",
        "allow_ids",
        "deny_ids",
        "pinned",
        "versions",
    }
)
_RULE_KEYS = frozenset({"pattern", "kind", "region", "region_map"})
_PINNED_KEYS = frozenset(
    {"id", "slug", "name", "region", "kind", "season"}
)
_ALLOW_KEYS = frozenset({"id", "region", "kind"})
_STATUSES = frozenset({"upcoming", "ongoing", "completed"})
_SOURCES = frozenset({"pinned", "discovered", "allow_id"})
_REGISTRY_EVENT_KEYS = frozenset(
    {"id", "slug", "name", "region", "kind", "season", "status", "source"}
)
_REGISTRY_KEYS = frozenset({"schema_version", "events"})
_SLUG_RE = re.compile(r"^[a-z0-9-]+$")


class EventRegistryError(Exception):
    """Invalid policy or registry file, or an unknown version.

    Every message includes the offending file's path where one applies,
    so the pipeline's exit-code-2 log line points at the exact file a
    human must fix.
    """


@dataclass(frozen=True)
class DiscoveryRule:
    """One anchored title-matching rule from the discovery policy.

    Attributes:
        pattern: The regex template as written in the policy, with any
            ``{season}`` placeholder left unsubstituted.
        kind: The event kind the rule assigns (one of ``regional``,
            ``masters``, ``champions``, ``other``).
        region: The fixed region the rule assigns, or ``None`` when
            the region is captured by the named ``region`` group and
            mapped through :attr:`region_map`.
        region_map: Mapping of regex capture values to region names;
            empty when :attr:`region` is fixed.
    """

    pattern: str
    kind: str
    region: str | None
    region_map: Mapping[str, str]


@dataclass(frozen=True)
class PinnedEvent:
    """One pinned (never-discovered) event copied into every registry.

    Attributes:
        id: The numeric vlr.gg event id.
        slug: The event URL slug.
        name: The event display name (hub title / match header name).
        region: One of ``utils.config.SCOPE_REGIONS``.
        kind: One of the allowed event kinds.
        season: The VCT season year the event belongs to.
    """

    id: int
    slug: str
    name: str
    region: str
    kind: str
    season: int


@dataclass(frozen=True)
class AllowId:
    """One explicit allow-id override from the discovery policy.

    Attributes:
        id: The numeric vlr.gg event id to always track.
        region: The region to tag the event with.
        kind: The event kind to tag the event with.
    """

    id: int
    region: str
    kind: str


@dataclass(frozen=True)
class DiscoveryPolicy:
    """The validated contents of ``event_discovery.json``.

    Attributes:
        min_season: Lowest season year scanned when not overridden.
        hub_url_template: Hub URL template containing ``{season}``.
        rules: Title-matching rules in policy order (first match wins).
        allow_ids: Explicit allow-id overrides.
        deny_ids: Event ids never tracked (always wins).
        pinned: Events copied into every registry.
        versions: Map of dataset version to selected regions tuple.
    """

    min_season: int
    hub_url_template: str
    rules: tuple[DiscoveryRule, ...]
    allow_ids: tuple[AllowId, ...]
    deny_ids: tuple[int, ...]
    pinned: tuple[PinnedEvent, ...]
    versions: Mapping[str, tuple[str, ...]]


def _positive_int(value: Any, where: str, path: Path) -> int:
    """Validate that ``value`` is a positive non-bool integer.

    Args:
        value: The JSON value to validate.
        where: Field name used in the error message.
        path: Policy file path used in the error message.

    Returns:
        The validated integer.

    Raises:
        EventRegistryError: If ``value`` is a bool, not an int, or is
            not positive.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise EventRegistryError(
            f"{path}: {where} must be an integer, got {value!r}"
        )
    if value <= 0:
        raise EventRegistryError(
            f"{path}: {where} must be positive, got {value!r}"
        )
    return value


def _region_value(value: Any, where: str, path: Path) -> str:
    """Validate that a region string is a known scope region.

    Args:
        value: The JSON value to validate.
        where: Field name used in the error message.
        path: Policy file path used in the error message.

    Returns:
        The validated region string.

    Raises:
        EventRegistryError: If ``value`` is not a string or not in
            :data:`utils.config.SCOPE_REGIONS`.
    """
    if not isinstance(value, str) or value not in SCOPE_REGIONS:
        raise EventRegistryError(
            f"{path}: {where} must be one of "
            f"{sorted(SCOPE_REGIONS)}, got {value!r}"
        )
    return value


def _kind_value(value: Any, where: str, path: Path) -> str:
    """Validate that an event kind is one of the allowed kinds.

    Args:
        value: The JSON value to validate.
        where: Field name used in the error message.
        path: Policy file path used in the error message.

    Returns:
        The validated kind string.

    Raises:
        EventRegistryError: If ``value`` is not a string or not in
            the allowed kind set.
    """
    if not isinstance(value, str) or value not in _KINDS:
        raise EventRegistryError(
            f"{path}: {where} must be one of {sorted(_KINDS)}, "
            f"got {value!r}"
        )
    return value


def _require_mapping(value: Any, where: str, path: Path) -> Mapping[str, Any]:
    """Validate that ``value`` is a JSON object (dict).

    Args:
        value: The JSON value to validate.
        where: Field name used in the error message.
        path: Policy file path used in the error message.

    Returns:
        The validated mapping.

    Raises:
        EventRegistryError: If ``value`` is not a dict.
    """
    if not isinstance(value, dict):
        raise EventRegistryError(
            f"{path}: {where} must be an object, got {value!r}"
        )
    return value


def _require_list(value: Any, where: str, path: Path) -> list[Any]:
    """Validate that ``value`` is a JSON array (list).

    Args:
        value: The JSON value to validate.
        where: Field name used in the error message.
        path: Policy file path used in the error message.

    Returns:
        The validated list.

    Raises:
        EventRegistryError: If ``value`` is not a list.
    """
    if not isinstance(value, list):
        raise EventRegistryError(
            f"{path}: {where} must be a list, got {value!r}"
        )
    return value


def _check_keys(
    obj: Mapping[str, Any],
    allowed: frozenset[str],
    required: frozenset[str],
    where: str,
    path: Path,
) -> None:
    """Check an object's keys against allowed and required sets.

    Args:
        obj: The mapping whose keys are checked.
        allowed: The exact set of keys the object may carry.
        required: The keys the object must carry.
        where: Field name used in the error message.
        path: Policy file path used in the error message.

    Returns:
        Nothing.

    Raises:
        EventRegistryError: If an unknown key is present or a required
            key is missing.
    """
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise EventRegistryError(
            f"{path}: {where} has unknown key(s) {unknown}"
        )
    missing = sorted(required - set(obj))
    if missing:
        raise EventRegistryError(
            f"{path}: {where} is missing key(s) {missing}"
        )


def _parse_rule(
    index: int, raw: Any, path: Path
) -> DiscoveryRule:
    """Validate and build one :class:`DiscoveryRule`.

    Args:
        index: Position of the rule in the policy's ``rules`` list,
            used in error messages.
        raw: The raw JSON value of the rule.
        path: Policy file path used in error messages.

    Returns:
        The validated rule.

    Raises:
        EventRegistryError: If any field is malformed, the pattern does
            not compile, is not anchored, or the region/region_map
            combination is invalid.
    """
    where = f"rules[{index}]"
    obj = _require_mapping(raw, where, path)
    required = frozenset({"pattern", "kind"})
    if "region" in obj or "region_map" in obj:
        required = required | (
            {"region"} if "region" in obj else {"region_map"}
        )
    _check_keys(obj, _RULE_KEYS, required, where, path)
    if "region" in obj and "region_map" in obj:
        raise EventRegistryError(
            f"{path}: {where} has both region and region_map"
        )
    pattern = obj["pattern"]
    if not isinstance(pattern, str) or not pattern:
        raise EventRegistryError(
            f"{path}: {where}.pattern must be a non-empty string"
        )
    if not pattern.startswith("^") or not pattern.endswith("$"):
        raise EventRegistryError(
            f"{path}: {where}.pattern must be anchored with ^ and $"
        )
    # Never call .format on a regex: replace the season token literally
    # so regex quantifiers like {12} are untouched.
    sample = pattern.replace("{season}", "2027")
    try:
        compiled = re.compile(sample)
    except re.error as exc:
        raise EventRegistryError(
            f"{path}: {where}.pattern does not compile: {exc}"
        ) from exc
    kind = _kind_value(obj["kind"], f"{where}.kind", path)
    has_region = "region" in obj
    has_map = "region_map" in obj
    if has_region == has_map:
        raise EventRegistryError(
            f"{path}: {where} must set exactly one of region or "
            "region_map"
        )
    if has_region:
        if "region" in compiled.groupindex:
            raise EventRegistryError(
                f"{path}: {where}.pattern has a region group but "
                "region_map is not set"
            )
        region = _region_value(
            obj["region"], f"{where}.region", path
        )
        return DiscoveryRule(
            pattern=pattern, kind=kind, region=region, region_map={}
        )
    raw_map = _require_mapping(
        obj["region_map"], f"{where}.region_map", path
    )
    if not raw_map:
        raise EventRegistryError(
            f"{path}: {where}.region_map must not be empty"
        )
    if "region" not in compiled.groupindex:
        raise EventRegistryError(
            f"{path}: {where}.pattern has no (?P<region>...) group"
        )
    region_map: dict[str, str] = {}
    for key, value in raw_map.items():
        if not isinstance(key, str) or not key:
            raise EventRegistryError(
                f"{path}: {where}.region_map keys must be non-empty "
                f"strings, got {key!r}"
            )
        region_map[key] = _region_value(
            value, f"{where}.region_map[{key!r}]", path
        )
    return DiscoveryRule(
        pattern=pattern, kind=kind, region=None, region_map=region_map
    )


def _parse_pinned(index: int, raw: Any, path: Path) -> PinnedEvent:
    """Validate and build one :class:`PinnedEvent`.

    Args:
        index: Position of the entry in ``pinned``.
        raw: The raw JSON value of the entry.
        path: Policy file path used in error messages.

    Returns:
        The validated pinned event.

    Raises:
        EventRegistryError: If any field is missing or malformed.
    """
    where = f"pinned[{index}]"
    obj = _require_mapping(raw, where, path)
    _check_keys(obj, _PINNED_KEYS, _PINNED_KEYS, where, path)
    event_id = _positive_int(obj["id"], f"{where}.id", path)
    slug = obj["slug"]
    if not isinstance(slug, str) or not _SLUG_RE.match(slug):
        raise EventRegistryError(
            f"{path}: {where}.slug must match ^[a-z0-9-]+$, "
            f"got {slug!r}"
        )
    name = obj["name"]
    if not isinstance(name, str) or not name.strip():
        raise EventRegistryError(
            f"{path}: {where}.name must be a non-empty string"
        )
    region = _region_value(obj["region"], f"{where}.region", path)
    kind = _kind_value(obj["kind"], f"{where}.kind", path)
    season = _positive_int(obj["season"], f"{where}.season", path)
    return PinnedEvent(
        id=event_id,
        slug=slug,
        name=name,
        region=region,
        kind=kind,
        season=season,
    )


def _parse_allow_id(index: int, raw: Any, path: Path) -> AllowId:
    """Validate and build one :class:`AllowId`.

    Args:
        index: Position of the entry in ``allow_ids``.
        raw: The raw JSON value of the entry.
        path: Policy file path used in error messages.

    Returns:
        The validated allow-id entry.

    Raises:
        EventRegistryError: If any field is missing or malformed.
    """
    where = f"allow_ids[{index}]"
    obj = _require_mapping(raw, where, path)
    _check_keys(obj, _ALLOW_KEYS, _ALLOW_KEYS, where, path)
    event_id = _positive_int(obj["id"], f"{where}.id", path)
    region = _region_value(obj["region"], f"{where}.region", path)
    kind = _kind_value(obj["kind"], f"{where}.kind", path)
    return AllowId(id=event_id, region=region, kind=kind)


def _parse_versions(
    raw: Any, path: Path
) -> dict[str, tuple[str, ...]]:
    """Validate the policy's ``versions`` mapping.

    Args:
        raw: The raw JSON value of ``versions``.
        path: Policy file path used in error messages.

    Returns:
        A dict mapping each version name to its tuple of regions.

    Raises:
        EventRegistryError: If the mapping is empty or any entry has a
            bad name, unknown key, or invalid/non-list/empty regions.
    """
    obj = _require_mapping(raw, "versions", path)
    if not obj:
        raise EventRegistryError(
            f"{path}: versions must not be empty"
        )
    versions: dict[str, tuple[str, ...]] = {}
    for name, spec in obj.items():
        where = f"versions[{name!r}]"
        if not isinstance(name, str) or not name:
            raise EventRegistryError(
                f"{path}: versions keys must be non-empty strings"
            )
        spec_obj = _require_mapping(spec, where, path)
        _check_keys(
            spec_obj,
            frozenset({"regions"}),
            frozenset({"regions"}),
            where,
            path,
        )
        regions_raw = _require_list(
            spec_obj["regions"], f"{where}.regions", path
        )
        if not regions_raw:
            raise EventRegistryError(
                f"{path}: {where}.regions must not be empty"
            )
        regions = tuple(
            _region_value(value, f"{where}.regions[{i}]", path)
            for i, value in enumerate(regions_raw)
        )
        versions[name] = regions
    return versions


def load_policy(path: Path | str = DEFAULT_POLICY_PATH) -> DiscoveryPolicy:
    """Load and validate the discovery policy JSON file.

    Args:
        path: Path to the policy JSON file. Defaults to the repo-root
            ``event_discovery.json``.

    Returns:
        The validated :class:`DiscoveryPolicy`.

    Raises:
        EventRegistryError: If the file is missing, is not valid JSON,
            has an unsupported ``schema_version``, unknown/missing
            keys, or any malformed field (bad regex, unanchored
            pattern, bad region or kind, duplicate or invalid ids, a
            deny id that is also pinned, bad pinned slug, empty
            versions, or a bad ``hub_url_template``). The message
            always includes the file path.
    """
    path = Path(path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EventRegistryError(
            f"{path}: cannot read policy file: {exc}"
        ) from exc
    try:
        raw = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise EventRegistryError(
            f"{path}: invalid JSON: {exc}"
        ) from exc
    obj = _require_mapping(raw, "policy", path)
    _check_keys(obj, _POLICY_KEYS, _POLICY_KEYS, "policy", path)
    schema_version = obj["schema_version"]
    if schema_version != 1 or isinstance(schema_version, bool):
        raise EventRegistryError(
            f"{path}: unsupported schema_version {schema_version!r}"
        )
    min_season = obj["min_season"]
    if isinstance(min_season, bool) or not isinstance(min_season, int):
        raise EventRegistryError(
            f"{path}: min_season must be an integer, got {min_season!r}"
        )
    if min_season < 2024:
        raise EventRegistryError(
            f"{path}: min_season must be >= 2024, got {min_season!r}"
        )
    template = obj["hub_url_template"]
    if not isinstance(template, str) or "{season}" not in template:
        raise EventRegistryError(
            f"{path}: hub_url_template must be a string containing "
            f"{{season}}, got {template!r}"
        )
    try:
        season_hub_url(template, 2027)
    except ValueError as exc:
        raise EventRegistryError(
            f"{path}: hub_url_template is invalid: {exc}"
        ) from exc

    rules_raw = _require_list(obj["rules"], "rules", path)
    if not rules_raw:
        raise EventRegistryError(f"{path}: rules must not be empty")
    rules = tuple(
        _parse_rule(i, item, path) for i, item in enumerate(rules_raw)
    )

    allow_raw = _require_list(obj["allow_ids"], "allow_ids", path)
    allow_ids = tuple(
        _parse_allow_id(i, item, path)
        for i, item in enumerate(allow_raw)
    )
    pinned_raw = _require_list(obj["pinned"], "pinned", path)
    pinned = tuple(
        _parse_pinned(i, item, path)
        for i, item in enumerate(pinned_raw)
    )
    deny_raw = _require_list(obj["deny_ids"], "deny_ids", path)
    deny_ids = tuple(
        _positive_int(value, f"deny_ids[{i}]", path)
        for i, value in enumerate(deny_raw)
    )

    seen_pinned: set[int] = set()
    for event in pinned:
        if event.id in seen_pinned:
            raise EventRegistryError(
                f"{path}: duplicate pinned id {event.id}"
            )
        seen_pinned.add(event.id)
    seen_allow: set[int] = set()
    for allow in allow_ids:
        if allow.id in seen_allow:
            raise EventRegistryError(
                f"{path}: duplicate allow_ids id {allow.id}"
            )
        if allow.id in seen_pinned:
            raise EventRegistryError(
                f"{path}: id {allow.id} appears in both pinned and "
                "allow_ids"
            )
        seen_allow.add(allow.id)
    seen_deny: set[int] = set()
    for event_id in deny_ids:
        if event_id in seen_deny:
            raise EventRegistryError(
                f"{path}: duplicate deny_ids id {event_id}"
            )
        if event_id in seen_pinned:
            raise EventRegistryError(
                f"{path}: deny id {event_id} may not also be pinned"
            )
        seen_deny.add(event_id)

    versions = _parse_versions(obj["versions"], path)
    return DiscoveryPolicy(
        min_season=min_season,
        hub_url_template=template,
        rules=rules,
        allow_ids=allow_ids,
        deny_ids=deny_ids,
        pinned=pinned,
        versions=versions,
    )


@dataclass(frozen=True)
class TrackedEvent:
    """One event in the tracked-events registry.

    Attributes:
        id: The numeric vlr.gg event id.
        slug: The event URL slug.
        name: The event display name (hub title, whitespace-normalised).
        region: One of ``utils.config.SCOPE_REGIONS``.
        kind: One of the allowed event kinds.
        season: The VCT season year the event belongs to.
        status: ``"upcoming"``, ``"ongoing"``, ``"completed"`` or
            ``None`` when the hub card carried no status label.
        source: How the event entered the registry: ``"pinned"``,
            ``"discovered"`` or ``"allow_id"``.
    """

    id: int
    slug: str
    name: str
    region: str
    kind: str
    season: int
    status: str | None
    source: str

    def completed_url(self) -> str:
        """Build the vlr.gg completed-matches listing URL for the event.

        Args:
            Nothing.

        Returns:
            The event's ``?group=completed`` listing URL, matching the
            legacy ``config.json`` ``event_urls`` shape exactly.

        Raises:
            Nothing.
        """
        return (
            f"{BASE_URL}/event/matches/{self.id}/{self.slug}/"
            "?group=completed"
        )

    def upcoming_url(self) -> str:
        """Build the vlr.gg upcoming-matches listing URL for the event.

        Args:
            Nothing.

        Returns:
            The event's ``?group=upcoming`` listing URL, matching the
            legacy ``config.json`` ``fixture_event_urls`` shape exactly.

        Raises:
            Nothing.
        """
        return (
            f"{BASE_URL}/event/matches/{self.id}/{self.slug}/"
            "?group=upcoming"
        )


@dataclass(frozen=True)
class ScopeMember:
    """One event belonging to a materialised dataset scope.

    A scope member is either a static seed event from the scope's
    ``config.json`` event list or a registry event selected for the
    scope's ``tracked_events_version``. It carries everything the
    scraper and materialiser need to fetch and filter the event.

    Attributes:
        id: The numeric vlr.gg event id.
        name: The event display name (the match-page event header name).
        region: One of :data:`utils.config.SCOPE_REGIONS`.
        completed_url: The event's completed-matches listing URL.
        required: Whether zero matches for this member is an error
            (seed events and completed registry events are required).
        refresh_listing: Whether the scraper should force-refresh this
            event's listing page on every run (``False`` for the frozen
            seed events, ``True`` for registry events).
        scrape: Whether the scraper should fetch this event's listing
            at all (``False`` for upcoming registry events).
    """

    id: int
    name: str
    region: str
    completed_url: str
    required: bool
    refresh_listing: bool
    scrape: bool


def scope_members(
    scope: EventScope,
    registry: Sequence[TrackedEvent],
    policy: DiscoveryPolicy,
) -> tuple[ScopeMember, ...]:
    """Build the ordered members of an event scope.

    Seed events from the scope's ``config.json`` list come first, in
    config order, always required and scraped with a cached listing. When
    the scope names a ``tracked_events_version``, the registry events
    selected for that policy version follow in registry order, skipping
    any id already present in the seed (so pinned seed events are never
    duplicated). Their ``required`` is true only when completed,
    ``refresh_listing`` is always true, and ``scrape`` is false while
    they are still upcoming.

    Args:
        scope: The validated event scope from :mod:`utils.config`.
        registry: The tracked events in registry order.
        policy: The validated discovery policy with ``versions``.

    Returns:
        The scope members in seed-then-registry order.

    Raises:
        EventRegistryError: If ``scope.tracked_events_version`` names a
            version not defined in ``policy.versions`` (propagated from
            :func:`select_events`).
    """
    seen_ids: set[int] = set()
    members: list[ScopeMember] = []
    for event in scope.events:
        seen_ids.add(event.id)
        members.append(
            ScopeMember(
                id=event.id,
                name=event.name,
                region=event.region,
                completed_url=event.url,
                required=True,
                refresh_listing=False,
                scrape=True,
            )
        )
    if scope.tracked_events_version is None:
        return tuple(members)
    selected = select_events(
        registry, policy, scope.tracked_events_version
    )
    for event in selected:
        if event.id in seen_ids:
            continue
        seen_ids.add(event.id)
        completed = event.status == "completed"
        members.append(
            ScopeMember(
                id=event.id,
                name=event.name,
                region=event.region,
                completed_url=event.completed_url(),
                required=completed,
                refresh_listing=True,
                scrape=event.status != "upcoming",
            )
        )
    return tuple(members)


def classify_card(
    card: EventCard, policy: DiscoveryPolicy, season: int
) -> TrackedEvent | None:
    """Classify one hub card into a tracked event, or ``None``.

    A denied id is never tracked (deny always wins). An allow-id entry
    tracks the card with the policy's region/kind override. Otherwise
    the first matching rule wins; no match returns ``None``.

    Args:
        card: The parsed hub event card.
        policy: The validated discovery policy.
        season: The VCT season year the card was discovered under.

    Returns:
        The resulting :class:`TrackedEvent`, or ``None`` when the card
        is denied or matches no rule.

    Raises:
        EventRegistryError: If a region-map rule matched a capture
            value that has no entry in its ``region_map`` (a policy
            that the loader could not fully verify).
    """
    if card.id in policy.deny_ids:
        return None
    for allow in policy.allow_ids:
        if allow.id == card.id:
            return TrackedEvent(
                id=card.id,
                slug=card.slug,
                name=card.title,
                region=allow.region,
                kind=allow.kind,
                season=season,
                status=card.status,
                source="allow_id",
            )
    for rule in policy.rules:
        pattern = rule.pattern.replace("{season}", str(season))
        match = re.match(pattern, card.title)
        if match is None:
            continue
        if rule.region is not None:
            region = rule.region
        else:
            captured = match.groupdict().get("region")
            if captured is None or captured not in rule.region_map:
                raise EventRegistryError(
                    f"rule {rule.pattern!r} matched region "
                    f"{captured!r} with no region_map entry"
                )
            region = rule.region_map[captured]
        return TrackedEvent(
            id=card.id,
            slug=card.slug,
            name=card.title,
            region=region,
            kind=rule.kind,
            season=season,
            status=card.status,
            source="discovered",
        )
    return None


def is_unclassified(
    card: EventCard,
    season: int,
    policy: DiscoveryPolicy | None = None,
) -> bool:
    """Report whether a hub card looks like a VCT event but is untracked.

    Cards whose title begins with ``"VCT <season>:"`` or
    ``"Valorant "`` are reported as unclassified when no rule (or
    allow-id) tracks them and their id is not denied, so a human can
    add an ``allow_ids`` entry if appropriate.

    Args:
        card: The parsed hub event card.
        season: The VCT season year the card was discovered under.
        policy: The validated discovery policy. When omitted, only the
            title-prefix heuristic is checked; callers with a policy
            (``discover_events``) pass it so classification and deny
            ids are honoured.

    Returns:
        ``True`` when the card should be reported as unclassified.

    Raises:
        EventRegistryError: Propagated from :func:`classify_card` if a
            region-map rule cannot resolve a capture value.
    """
    prefix = f"VCT {season}:"
    looks_vct = card.title.startswith(prefix) or card.title.startswith(
        "Valorant "
    )
    if not looks_vct:
        return False
    if policy is None:
        return True
    if card.id in policy.deny_ids:
        return False
    return classify_card(card, policy, season) is None


def _event_to_dict(event: TrackedEvent) -> dict[str, Any]:
    """Convert a :class:`TrackedEvent` to its registry JSON object.

    Args:
        event: The event to serialise.

    Returns:
        A dict with the eight registry fields.

    Raises:
        Nothing.
    """
    return {
        "id": event.id,
        "slug": event.slug,
        "name": event.name,
        "region": event.region,
        "kind": event.kind,
        "season": event.season,
        "status": event.status,
        "source": event.source,
    }


def merge_registry(
    existing: Sequence[TrackedEvent],
    discovered: Sequence[TrackedEvent],
    policy: DiscoveryPolicy,
) -> tuple[TrackedEvent, ...]:
    """Merge discovered events into the existing registry.

    Existing events stay unless denied; discovered events are upserted
    by id (a new status or name replaces the old entry); pinned events
    are forced in as ``status="completed"``, ``source="pinned"`` and
    override any same-id entry. The result is sorted by
    ``(season, id)``.

    Args:
        existing: The currently tracked events.
        discovered: Events classified from this run's hub pages.
        policy: The validated discovery policy (supplies deny ids and
            pinned events).

    Returns:
        The merged, sorted tuple of tracked events.

    Raises:
        Nothing.
    """
    merged: dict[int, TrackedEvent] = {
        event.id: event
        for event in existing
        if event.id not in policy.deny_ids
    }
    for event in discovered:
        if event.id in policy.deny_ids:
            continue
        merged[event.id] = event
    for pinned in policy.pinned:
        merged[pinned.id] = TrackedEvent(
            id=pinned.id,
            slug=pinned.slug,
            name=pinned.name,
            region=pinned.region,
            kind=pinned.kind,
            season=pinned.season,
            status="completed",
            source="pinned",
        )
    return tuple(sorted(merged.values(), key=lambda e: (e.season, e.id)))


def _parse_registry_event(
    index: int, raw: Any, path: Path
) -> TrackedEvent:
    """Validate and build one registry event.

    Args:
        index: Position in the registry's ``events`` list.
        raw: The raw JSON object for the event.
        path: Registry file path used in error messages.

    Returns:
        The validated :class:`TrackedEvent`.

    Raises:
        EventRegistryError: If any field is missing or malformed.
    """
    where = f"events[{index}]"
    obj = _require_mapping(raw, where, path)
    _check_keys(
        obj, _REGISTRY_EVENT_KEYS, _REGISTRY_EVENT_KEYS, where, path
    )
    event_id = _positive_int(obj["id"], f"{where}.id", path)
    slug = obj["slug"]
    if not isinstance(slug, str) or not _SLUG_RE.match(slug):
        raise EventRegistryError(
            f"{path}: {where}.slug must match ^[a-z0-9-]+$, "
            f"got {slug!r}"
        )
    name = obj["name"]
    if not isinstance(name, str) or not name.strip():
        raise EventRegistryError(
            f"{path}: {where}.name must be a non-empty string"
        )
    region = _region_value(obj["region"], f"{where}.region", path)
    kind = _kind_value(obj["kind"], f"{where}.kind", path)
    season = _positive_int(obj["season"], f"{where}.season", path)
    status = obj["status"]
    if status is not None and (
        not isinstance(status, str) or status not in _STATUSES
    ):
        raise EventRegistryError(
            f"{path}: {where}.status must be one of "
            f"{sorted(_STATUSES)} or null, got {status!r}"
        )
    source = obj["source"]
    if not isinstance(source, str) or source not in _SOURCES:
        raise EventRegistryError(
            f"{path}: {where}.source must be one of "
            f"{sorted(_SOURCES)}, got {source!r}"
        )
    return TrackedEvent(
        id=event_id,
        slug=slug,
        name=name,
        region=region,
        kind=kind,
        season=season,
        status=status,
        source=source,
    )


def load_registry(
    path: Path | str = DEFAULT_REGISTRY_PATH,
) -> tuple[TrackedEvent, ...]:
    """Load and validate the tracked-events registry JSON file.

    Args:
        path: Path to the registry JSON file. Defaults to the repo-root
            ``tracked_events.json``.

    Returns:
        The registry's events in file order.

    Raises:
        EventRegistryError: If the file is missing or unreadable, is
            not valid JSON, has a bad ``schema_version``, an
            unknown/missing key, an invalid field type/region/kind/
            status/source, or duplicate ids. The message includes the
            file path.
    """
    path = Path(path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EventRegistryError(
            f"{path}: cannot read registry file: {exc}"
        ) from exc
    try:
        raw = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise EventRegistryError(
            f"{path}: invalid JSON: {exc}"
        ) from exc
    obj = _require_mapping(raw, "registry", path)
    _check_keys(obj, _REGISTRY_KEYS, _REGISTRY_KEYS, "registry", path)
    schema_version = obj["schema_version"]
    if schema_version != 1 or isinstance(schema_version, bool):
        raise EventRegistryError(
            f"{path}: unsupported schema_version {schema_version!r}"
        )
    events_raw = _require_list(obj["events"], "events", path)
    events = tuple(
        _parse_registry_event(i, item, path)
        for i, item in enumerate(events_raw)
    )
    seen: set[int] = set()
    for event in events:
        if event.id in seen:
            raise EventRegistryError(
                f"{path}: duplicate registry id {event.id}"
            )
        seen.add(event.id)
    return events


def registry_to_json(events: Sequence[TrackedEvent]) -> str:
    """Serialize tracked events in the deterministic registry format.

    Events are sorted by ``(season, id)``; the JSON is
    ``indent=2``, ``sort_keys=True``, ``ensure_ascii=False`` with a
    trailing newline, and carries no timestamp fields (D6).

    Args:
        events: The events to serialize.

    Returns:
        The complete JSON document text including the trailing newline.

    Raises:
        Nothing expected; serialization can raise ``TypeError`` only
            for non-:class:`TrackedEvent` entries (a programming
            error).
    """
    ordered = sorted(events, key=lambda e: (e.season, e.id))
    payload = {
        "schema_version": 1,
        "events": [_event_to_dict(event) for event in ordered],
    }
    return (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    )


def write_registry_if_changed(
    path: Path | str, events: Sequence[TrackedEvent]
) -> bool:
    """Write the registry atomically only when its content changes.

    The new content is compared with the existing file's text; when it
    is identical the file is not touched and ``False`` is returned.
    Otherwise the content is written to a temp file in the same
    directory, fsynced, and ``os.replace``-d onto ``path``.

    Args:
        path: Destination registry file path.
        events: The events to serialize.

    Returns:
        ``True`` when the file was written, ``False`` when it was
        already up to date.

    Raises:
        OSError: If the directory cannot be created, the existing file
            cannot be read, the temp file cannot be written, or the
            replace fails.
    """
    path = Path(path)
    content = registry_to_json(events)
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current == content:
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass
    return True


def select_events(
    events: Sequence[TrackedEvent],
    policy: DiscoveryPolicy,
    version: str,
) -> tuple[TrackedEvent, ...]:
    """Select the tracked events a dataset version should scrape.

    Args:
        events: The tracked events (registry order preserved).
        policy: The validated discovery policy with ``versions``.
        version: The dataset version name, e.g. ``"v1"``.

    Returns:
        The events whose region is selected for ``version``, in input
        order.

    Raises:
        EventRegistryError: If ``version`` is not defined in the
            policy's ``versions``.
    """
    if version not in policy.versions:
        known = ", ".join(sorted(policy.versions)) or "(none)"
        raise EventRegistryError(
            f"unknown event-registry version {version!r}; "
            f"known versions: {known}"
        )
    regions = set(policy.versions[version])
    return tuple(event for event in events if event.region in regions)


def completed_scrape_urls(
    selected: Sequence[TrackedEvent],
) -> tuple[str, ...]:
    """Build the completed-match listing URLs for selected events.

    Args:
        selected: Selected tracked events in registry order.

    Returns:
        The ``completed_url()`` of every event whose status is not
        ``"upcoming"``, in input order.

    Raises:
        Nothing.
    """
    return tuple(
        event.completed_url()
        for event in selected
        if event.status != "upcoming"
    )


def fixture_scrape_urls(
    selected: Sequence[TrackedEvent],
) -> tuple[str, ...]:
    """Build the upcoming-match listing URLs for selected events.

    Args:
        selected: Selected tracked events in registry order.

    Returns:
        The ``upcoming_url()`` of every event whose status is not
        ``"completed"``, in input order.

    Raises:
        Nothing.
    """
    return tuple(
        event.upcoming_url()
        for event in selected
        if event.status != "completed"
    )
