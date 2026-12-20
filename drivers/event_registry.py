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
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scraper.events import season_hub_url
from utils.config import SCOPE_REGIONS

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
