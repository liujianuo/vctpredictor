"""Event catalog, status index and home-window derivation (P41a, v6).

Everything the presentation artifact needs to list events and choose
the Home page's fixture list is computed here, in Python, and shipped
in the contract (standing decision 4: the frontend does no date math
beyond formatting).

The module is pure apart from the single file read in
:func:`load_tracked_events`; it imports only the standard library and
:mod:`presentation.contract`.

Public surface:

- :class:`EventMeta` — one catalog entry (id, name, kind, region,
  season, tracked status, source).
- :class:`EventCatalog` — the merged, name-indexed catalog.
- :func:`load_tracked_events` — fail-soft reader for the repo-root
  ``tracked_events.json`` registry.
- :func:`build_event_catalog` — merge registry and config-scope
  events by id.
- :func:`fallback_event_key` — the stable name-derived key for an
  event with no resolved id.
- :func:`apply_event_index` — one pass that annotates every fixture
  and completed record with its event identity (plus
  ``in_home_window`` on fixtures) and derives the ``events`` list and
  the top-level ``home`` object.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import MappingProxyType

logger = logging.getLogger(__name__)

# The strict Home-page window: fixtures scheduled from generated_at
# through generated_at + HOME_WINDOW_DAYS (inclusive).
HOME_WINDOW_DAYS = 7

# An event is "current" (imminently upcoming) when its first fixture is
# scheduled within this many days of generated_at. Separate constant
# from HOME_WINDOW_DAYS so the two horizons can diverge later.
IMMINENT_DAYS = 7

# The schema pattern for resolved (numeric) and fallback event keys.
KEY_PATTERN = re.compile(
    r"^([1-9][0-9]*|n-([a-z0-9]+-)*[0-9a-f]{8})$"
)

# Allowed event metadata vocabularies.
EVENT_KINDS = frozenset({"regional", "masters", "champions", "other"})
EVENT_REGIONS = frozenset(
    {"emea", "americas", "pacific", "china", "international"}
)
TRACKED_STATUSES = frozenset({"upcoming", "ongoing", "completed"})

_SEASON_RE = re.compile(r"\b(20[0-9]{2})\b")
_CHAMPIONS_RE = re.compile(r"\bChampions\b")
_MASTERS_RE = re.compile(r"\bMasters\b")
_REGIONAL_RE = re.compile(
    r"^VCT 20[0-9]{2}: (EMEA|Americas|Pacific|China)\b"
)


def normalize_name(name: str) -> str:
    """Normalise an event name for exact lookup and key derivation.

    Collapses every run of whitespace to one space and strips leading
    and trailing whitespace; matching stays case-sensitive.

    Args:
        name: The raw event name.

    Returns:
        The whitespace-normalised name.
    """
    return " ".join(name.split())


@dataclass(frozen=True)
class EventMeta:
    """One catalog entry for an event.

    Attributes:
        event_id: The VLR event id (positive integer).
        name: The event display name.
        kind: One of :data:`EVENT_KINDS`, or ``None`` when unknown.
        region: One of :data:`EVENT_REGIONS`, or ``None`` when unknown.
        season: The event year, or ``None`` when unknown.
        tracked_status: One of :data:`TRACKED_STATUSES` when the
            registry carries a status, else ``None``.
        source: ``"registry"`` when the entry came from
            ``tracked_events.json`` (even if scope filled a missing
            field), else ``"scope"``.
    """

    event_id: int
    name: str
    kind: str | None = None
    region: str | None = None
    season: int | None = None
    tracked_status: str | None = None
    source: str = "registry"


@dataclass(frozen=True)
class EventCatalog:
    """An immutable event catalog with a normalised-name lookup index.

    Attributes:
        events: The merged entries, ordered by ascending event id.
        name_index: A mapping from whitespace-normalised source name to
            the merged :class:`EventMeta` (built automatically from
            ``events`` when not supplied).
    """

    events: tuple[EventMeta, ...] = ()
    name_index: Mapping[str, EventMeta] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Build the name index from ``events`` when it is empty.

        Returns:
            None.

        Raises:
            Nothing.
        """
        if not self.name_index:
            built = {
                normalize_name(event.name): event for event in self.events
            }
            object.__setattr__(
                self, "name_index", MappingProxyType(built)
            )

    @classmethod
    def empty(cls) -> EventCatalog:
        """Return an empty catalog.

        Returns:
            An :class:`EventCatalog` with no events.
        """
        return cls(())

    def lookup(self, name: str) -> EventMeta | None:
        """Look up an event by exact (whitespace-normalised) name.

        Args:
            name: The event name to look up.

        Returns:
            The matching :class:`EventMeta`, or ``None`` when the name
            is not in the catalog (or is not a string).
        """
        if not isinstance(name, str):
            return None
        return self.name_index.get(normalize_name(name))


def _valid_event_id(value: object) -> bool:
    """Return whether ``value`` is a positive int (excluding bools).

    Args:
        value: The candidate event id.

    Returns:
        ``True`` when ``value`` is an ``int`` greater than zero and not
        a ``bool``.
    """
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
    )


def _valid_name(value: object) -> bool:
    """Return whether ``value`` is a non-empty string.

    Args:
        value: The candidate event name.

    Returns:
        ``True`` when ``value`` is a string containing at least one
        non-whitespace character.
    """
    return isinstance(value, str) and value.strip() != ""


def _optional_kind(value: object) -> str | None:
    """Validate an optional event kind.

    Args:
        value: The candidate kind.

    Returns:
        ``value`` when it is an allowed kind string, else ``None``.
    """
    return value if value in EVENT_KINDS else None


def _optional_region(value: object) -> str | None:
    """Validate an optional event region.

    Args:
        value: The candidate region.

    Returns:
        ``value`` when it is an allowed region string, else ``None``.
    """
    return value if value in EVENT_REGIONS else None


def _optional_season(value: object) -> int | None:
    """Validate an optional event season.

    Args:
        value: The candidate season.

    Returns:
        ``value`` when it is an int (not a bool), else ``None``.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _optional_status(value: object) -> str | None:
    """Validate an optional tracked status.

    Args:
        value: The candidate status.

    Returns:
        ``value`` when it is an allowed status, else ``None``.
    """
    return value if value in TRACKED_STATUSES else None


def load_tracked_events(path) -> tuple[EventMeta, ...]:
    """Read the tracked-events registry fail-soft for display metadata.

    Never raises for data problems: a missing file logs one WARNING
    (event ids then come from the config scope only); an unreadable or
    undecodable file (invalid or truncated UTF-8), invalid JSON, a
    non-object top level, a wrong ``schema_version`` (must be the int
    1) or a non-list ``events`` logs one WARNING and returns ``()``.
    An entry whose ``id`` is not a positive int (bools rejected) or
    whose ``name`` is not a non-empty string is skipped with one
    aggregated WARNING naming the count. An optional field (``kind``,
    ``region``, ``season``, ``status``) with an invalid value becomes
    ``None`` for that field.

    Args:
        path: Path to the registry JSON file.

    Returns:
        The parsed :class:`EventMeta` entries (``source="registry"``),
        or ``()`` when the file is missing or unusable.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.warning(
            "tracked events file %s not found; event ids will come "
            "from config scopes only",
            path,
        )
        return ()
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(
            "tracked events file %s could not be read (%s); event ids "
            "will come from config scopes only",
            path,
            exc,
        )
        return ()
    try:
        doc = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning(
            "tracked events file %s is not valid JSON (%s); ignoring "
            "the registry",
            path,
            exc,
        )
        return ()
    if not isinstance(doc, dict):
        logger.warning(
            "tracked events file %s top level is not a JSON object; "
            "ignoring the registry",
            path,
        )
        return ()
    version = doc.get("schema_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != 1
    ):
        logger.warning(
            "tracked events file %s has unsupported schema_version "
            "%r (expected 1); ignoring the registry",
            path,
            version,
        )
        return ()
    raw_events = doc.get("events")
    if not isinstance(raw_events, list):
        logger.warning(
            "tracked events file %s has no 'events' list; ignoring "
            "the registry",
            path,
        )
        return ()
    metas: list[EventMeta] = []
    skipped = 0
    for entry in raw_events:
        if not isinstance(entry, Mapping):
            skipped += 1
            continue
        event_id = entry.get("id")
        name = entry.get("name")
        if not _valid_event_id(event_id) or not _valid_name(name):
            skipped += 1
            continue
        metas.append(
            EventMeta(
                event_id=event_id,
                name=name,
                kind=_optional_kind(entry.get("kind")),
                region=_optional_region(entry.get("region")),
                season=_optional_season(entry.get("season")),
                tracked_status=_optional_status(entry.get("status")),
                source="registry",
            )
        )
    if skipped:
        logger.warning(
            "tracked events file %s: skipped %d invalid event "
            "entr%s",
            path,
            skipped,
            "y" if skipped == 1 else "ies",
        )
    return tuple(metas)


def build_event_catalog(
    registry: Iterable[EventMeta],
    scope_events: Iterable[Mapping[str, object]],
) -> EventCatalog:
    """Merge registry and config-scope events into one catalog.

    Entries are merged by event id: a registry entry wins for every
    field it supplies, and a scope entry fills only fields the
    registry entry lacks (or stands alone when the id is not in the
    registry, with ``source="scope"``). The name index maps the
    whitespace-normalised name of every source name (registry and
    scope) to its merged entry. When one normalised name maps to two
    different ids, a WARNING is logged and the registry-sourced id
    wins, else the lower id.

    Args:
        registry: The :class:`EventMeta` entries read from the
            tracked-events registry.
        scope_events: An iterable of mappings ``{"id", "name",
            "region"}`` converted from the dataset version's config
            scope events. Entries with an invalid id or name are
            skipped.

    Returns:
        The merged :class:`EventCatalog`.
    """
    merged: dict[int, EventMeta] = {}
    # All (normalised name, id, is_registry) candidates for the index.
    candidates: list[tuple[str, int, bool]] = []
    for meta in registry:
        if meta.event_id not in merged:
            merged[meta.event_id] = meta
        candidates.append(
            (normalize_name(meta.name), meta.event_id, True)
        )
    for entry in scope_events:
        if not isinstance(entry, Mapping):
            continue
        event_id = entry.get("id")
        name = entry.get("name")
        if not _valid_event_id(event_id) or not _valid_name(name):
            continue
        region = _optional_region(entry.get("region"))
        existing = merged.get(event_id)
        if existing is None:
            merged[event_id] = EventMeta(
                event_id=event_id,
                name=name,
                kind=None,
                region=region,
                season=None,
                tracked_status=None,
                source="scope",
            )
        else:
            merged[event_id] = EventMeta(
                event_id=existing.event_id,
                name=existing.name,
                kind=existing.kind,
                region=(
                    existing.region
                    if existing.region is not None
                    else region
                ),
                season=existing.season,
                tracked_status=existing.tracked_status,
                source=existing.source,
            )
        candidates.append(
            (normalize_name(name), event_id, False)
        )
    by_name: dict[str, list[tuple[int, bool]]] = {}
    for norm_name, event_id, is_registry in candidates:
        by_name.setdefault(norm_name, []).append((event_id, is_registry))
    index: dict[str, EventMeta] = {}
    for norm_name, entries in by_name.items():
        ids = {event_id for event_id, _ in entries}
        if len(ids) == 1:
            chosen_id = next(iter(ids))
        else:
            registry_ids = [
                event_id
                for event_id, is_registry in entries
                if is_registry
            ]
            if registry_ids:
                chosen_id = min(registry_ids)
            else:
                chosen_id = min(ids)
            logger.warning(
                "event name %r maps to multiple ids %s; using id %d",
                norm_name,
                sorted(ids),
                chosen_id,
            )
        index[norm_name] = merged[chosen_id]
    ordered = tuple(
        merged[event_id] for event_id in sorted(merged)
    )
    return EventCatalog(ordered, MappingProxyType(index))


def fallback_event_key(name: str) -> str:
    """Derive the stable fallback key for an unresolved event name.

    The key is ``"n-" + slug + "-" + h`` (or ``"n-" + h`` when the slug
    is empty), where ``h`` is the first 8 hex characters of
    ``sha256(normalised_name)`` and ``slug`` is the NFKD-folded ASCII,
    lowercased name with runs of non-``[a-z0-9]`` replaced by ``-``,
    stripped of leading/trailing ``-``, truncated to 48 characters and
    stripped of any trailing ``-`` again.

    Args:
        name: The raw event name.

    Returns:
        The fallback event key matching :data:`KEY_PATTERN`.
    """
    normalized = normalize_name(name)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]
    ascii_text = (
        unicodedata.normalize("NFKD", normalized)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    slug = slug[:48].rstrip("-")
    if not slug:
        return f"n-{digest}"
    return f"n-{slug}-{digest}"


def infer_season(name: str) -> int | None:
    """Infer the event season from the first 20xx year token in a name.

    Args:
        name: The event name.

    Returns:
        The first four-digit year matching ``\\b20[0-9]{2}\\b``, or
        ``None`` when the name has none.
    """
    match = _SEASON_RE.search(name)
    if match is None:
        return None
    return int(match.group(1))


def infer_kind(name: str) -> str | None:
    """Infer the event kind from its name.

    ``Champions`` (word) maps to ``champions``, ``Masters`` (word) to
    ``masters``, and ``VCT 20xx: <region> ...`` to ``regional``;
    anything else yields ``None``.

    Args:
        name: The event name.

    Returns:
        The inferred kind string, or ``None``.
    """
    if _CHAMPIONS_RE.search(name):
        return "champions"
    if _MASTERS_RE.search(name):
        return "masters"
    if _REGIONAL_RE.match(name):
        return "regional"
    return None


def _parse_naive(value: object) -> datetime | None:
    """Parse a naive ISO-8601 timestamp, returning ``None`` if unusable.

    Args:
        value: The candidate timestamp (must be a string).

    Returns:
        The parsed naive :class:`datetime.datetime`, or ``None`` when
        ``value`` is not a string, is unparseable, or is
        timezone-aware.
    """
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        return None
    return parsed


def _parse_generated_at(generated_at: object) -> datetime:
    """Parse the artifact's ``generated_at`` or raise ``ValueError``.

    Args:
        generated_at: The artifact's generated-at string.

    Returns:
        The parsed naive :class:`datetime.datetime`.

    Raises:
        ValueError: If ``generated_at`` is not a naive, parseable
            ISO-8601 datetime string.
    """
    if not isinstance(generated_at, str):
        raise ValueError(  # noqa: TRY004
            f"generated_at {generated_at!r} is not an ISO-8601 string"
        )
    try:
        parsed = datetime.fromisoformat(generated_at)
    except ValueError as exc:
        raise ValueError(
            f"generated_at {generated_at!r} is not a valid ISO-8601 "
            f"datetime: {exc}"
        ) from exc
    if parsed.tzinfo is not None:
        raise ValueError(
            f"generated_at {generated_at!r} is timezone-aware; "
            "generated_at must be naive"
        )
    return parsed


def _event_identity(
    event_name: object, catalog: EventCatalog
) -> tuple[int | None, str, EventMeta | None, str]:
    """Resolve one record's event name against the catalog.

    Args:
        event_name: The record's ``event`` string.
        catalog: The event catalog to look up in.

    Returns:
        A tuple ``(event_id, event_key, meta, fallback_name)`` where
        ``meta`` is the catalog entry when resolved and
        ``fallback_name`` is the whitespace-normalised record name.
    """
    raw_name = event_name if isinstance(event_name, str) else ""
    meta = catalog.lookup(raw_name)
    fallback_name = normalize_name(raw_name)
    if meta is not None:
        return (
            meta.event_id,
            str(meta.event_id),
            meta,
            fallback_name,
        )
    return None, fallback_event_key(raw_name), None, fallback_name


def _event_status(
    *,
    n_fixtures: int,
    n_results: int,
    tracked_status: str | None,
    first_fixture_dt: datetime | None,
    generated_dt: datetime,
) -> str:
    """Apply the D4 event-status rules.

    Args:
        n_fixtures: Number of fixture records for the event.
        n_results: Number of result records for the event.
        tracked_status: The catalog's tracked status, or ``None``.
        first_fixture_dt: Earliest parseable fixture scheduled
            datetime, or ``None``.
        generated_dt: The artifact's parsed ``generated_at``.

    Returns:
        ``"completed"``, ``"current"`` or ``"upcoming"``.
    """
    if n_fixtures == 0 and tracked_status not in (
        "ongoing",
        "upcoming",
    ):
        return "completed"
    if n_fixtures == 0:
        return "current"
    if n_results >= 1 or tracked_status == "ongoing":
        return "current"
    if (
        first_fixture_dt is not None
        and first_fixture_dt
        <= generated_dt + timedelta(days=IMMINENT_DAYS)
    ):
        return "current"
    return "upcoming"


def apply_event_index(
    fixtures,
    results,
    *,
    generated_at: str,
    catalog: EventCatalog | None = None,
) -> tuple[list, list, list[dict], dict, dict]:
    """Annotate records with event identity and derive events and home.

    Returns **new** record dicts (the inputs are not mutated) with
    ``event_id`` / ``event_key`` (and ``in_home_window`` on fixtures)
    overwritten from the catalog and the D2/D6 rules, together with the
    ordered ``events`` list (D3-D5), the ``home`` object (D6) and a
    stats mapping. ``catalog=None`` is equivalent to an empty catalog.
    The function is idempotent on its own output.

    Args:
        fixtures: The upcoming fixture record dicts.
        results: The completed result record dicts.
        generated_at: The artifact's naive ISO-8601 ``generated_at``
            string (keyword-only).
        catalog: The event catalog to resolve event names against
            (keyword-only); ``None`` means an empty catalog.

    Returns:
        A tuple ``(new_fixtures, new_results, events, home, stats)``.
        All record dicts carry the resolved event fields (and fixtures
        also ``in_home_window``); ``events`` is the ordered
        ``EventSummary`` list; ``home`` is the ``HomeWindow`` mapping;
        ``stats`` has keys ``events``, ``current``, ``upcoming``,
        ``completed``, ``unresolved``, ``home_mode`` and
        ``home_fixtures``.

    Raises:
        ValueError: If ``generated_at`` is unparseable or
            timezone-aware.
    """
    if catalog is None:
        catalog = EventCatalog.empty()
    generated_dt = _parse_generated_at(generated_at)
    window_end_dt = generated_dt + timedelta(days=HOME_WINDOW_DAYS)
    bad_timestamp_records: list[str] = []

    def _record_dt(record: Mapping, kind: str) -> datetime | None:
        """Parse one record's scheduled_at, noting bad values.

        Args:
            record: The fixture or result record mapping.
            kind: The record kind used in the warning list.

        Returns:
            The parsed naive datetime, or ``None`` when the value is
            unparseable or timezone-aware.
        """
        value = record.get("scheduled_at")
        parsed = _parse_naive(value)
        if parsed is None:
            bad_timestamp_records.append(
                f"{kind}:{record.get('match_id')!r}={value!r}"
            )
        return parsed

    annotated_fixtures: list[dict] = []
    fixture_infos: list[dict] = []
    for fixture in fixtures:
        new_fixture = dict(fixture)
        event_id, event_key, meta, fallback_name = _event_identity(
            fixture.get("event"), catalog
        )
        new_fixture["event_id"] = event_id
        new_fixture["event_key"] = event_key
        scheduled_dt = _record_dt(fixture, "fixture")
        in_window = (
            scheduled_dt is not None
            and generated_dt <= scheduled_dt <= window_end_dt
        )
        new_fixture["in_home_window"] = in_window
        annotated_fixtures.append(new_fixture)
        fixture_infos.append(
            {
                "key": event_key,
                "event_id": event_id,
                "meta": meta,
                "fallback_name": fallback_name,
                "match_id": fixture.get("match_id"),
                "scheduled_dt": scheduled_dt,
                "scheduled_at": fixture.get("scheduled_at"),
                "in_home_window": in_window,
            }
        )

    annotated_results: list[dict] = []
    result_infos: list[dict] = []
    for result in results:
        new_result = dict(result)
        event_id, event_key, meta, fallback_name = _event_identity(
            result.get("event"), catalog
        )
        new_result["event_id"] = event_id
        new_result["event_key"] = event_key
        scheduled_dt = _record_dt(result, "result")
        annotated_results.append(new_result)
        result_infos.append(
            {
                "key": event_key,
                "event_id": event_id,
                "meta": meta,
                "fallback_name": fallback_name,
                "scheduled_dt": scheduled_dt,
                "scheduled_at": result.get("scheduled_at"),
            }
        )

    if bad_timestamp_records:
        logger.warning(
            "%d record(s) have an unparseable or timezone-aware "
            "scheduled_at and are excluded from event dates and the "
            "home window: %s",
            len(bad_timestamp_records),
            ", ".join(bad_timestamp_records),
        )

    groups: dict[str, dict] = {}
    for info in fixture_infos:
        group = groups.setdefault(
            info["key"],
            {
                "key": info["key"],
                "event_id": info["event_id"],
                "meta": info["meta"],
                "fallback_name": info["fallback_name"],
                "fixtures": [],
                "results": [],
            },
        )
        group["fixtures"].append(info)
    for info in result_infos:
        group = groups.setdefault(
            info["key"],
            {
                "key": info["key"],
                "event_id": info["event_id"],
                "meta": info["meta"],
                "fallback_name": info["fallback_name"],
                "fixtures": [],
                "results": [],
            },
        )
        group["results"].append(info)

    event_rows: list[dict] = []
    for key, group in groups.items():
        meta = group["meta"]
        normalized_name = group["fallback_name"]
        if meta is not None:
            name = meta.name
            kind = meta.kind
            if kind is None:
                kind = infer_kind(meta.name)
            region = meta.region
            season = meta.season
            if season is None:
                season = infer_season(meta.name)
            tracked_status = meta.tracked_status
        else:
            name = normalized_name
            kind = infer_kind(normalized_name)
            region = None
            season = infer_season(normalized_name)
            tracked_status = None
        dated: list[tuple[datetime, str]] = []
        fixture_dates: list[tuple[datetime, str]] = []
        for info in group["fixtures"]:
            if info["scheduled_dt"] is not None:
                item = (info["scheduled_dt"], info["scheduled_at"])
                dated.append(item)
                fixture_dates.append(item)
        for info in group["results"]:
            if info["scheduled_dt"] is not None:
                dated.append(
                    (info["scheduled_dt"], info["scheduled_at"])
                )
        first_match_at = None
        last_match_at = None
        if dated:
            first_match_at = min(dated, key=lambda p: (p[0], p[1]))[1]
            last_match_at = max(dated, key=lambda p: (p[0], p[1]))[1]
        first_fixture_dt = (
            min((p[0] for p in fixture_dates), default=None)
        )
        n_fixtures = len(group["fixtures"])
        n_results = len(group["results"])
        status = _event_status(
            n_fixtures=n_fixtures,
            n_results=n_results,
            tracked_status=tracked_status,
            first_fixture_dt=first_fixture_dt,
            generated_dt=generated_dt,
        )
        event_rows.append(
            {
                "key": key,
                "event_id": group["event_id"],
                "name": name,
                "kind": kind,
                "region": region,
                "season": season,
                "status": status,
                "first_match_at": first_match_at,
                "last_match_at": last_match_at,
                "n_fixtures": n_fixtures,
                "n_results": n_results,
                "_first_dt": (
                    min((p[0] for p in dated), default=None)
                ),
                "_last_dt": (
                    max((p[0] for p in dated), default=None)
                ),
            }
        )

    status_rank = {"current": 0, "upcoming": 1, "completed": 2}

    def _event_sort_key(row: dict):
        """Build the D5 ordering key for one event row.

        Args:
            row: The internal event row (with private datetime
                fields).

        Returns:
            A sort key tuple: status rank then status-specific date
            ordering with nulls last, then name and key.
        """
        name = row["name"]
        key = row["key"]
        if row["status"] == "completed":
            dt = row["_last_dt"]
            date_key = (
                (0, -dt.timestamp(), name, key)
                if dt is not None
                else (1, 0.0, name, key)
            )
        else:
            dt = row["_first_dt"]
            date_key = (
                (0, dt.timestamp(), name, key)
                if dt is not None
                else (1, 0.0, name, key)
            )
        return (status_rank[row["status"]], date_key)

    event_rows.sort(key=_event_sort_key)
    events = [
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in event_rows
    ]

    window_ids = sorted(
        {
            info["match_id"]
            for info in fixture_infos
            if info["in_home_window"]
        },
        key=lambda match_id: (
            min(
                (
                    info["scheduled_dt"]
                    for info in fixture_infos
                    if info["match_id"] == match_id
                ),
            ),
            match_id,
        ),
    )
    candidates = [
        info
        for info in fixture_infos
        if info["scheduled_dt"] is not None
        and info["scheduled_dt"] >= generated_dt
    ]
    if window_ids:
        mode = "window"
        match_ids = window_ids
    elif candidates:
        mode = "next"
        first_candidate_dt = min(
            info["scheduled_dt"] for info in candidates
        )
        next_end_dt = first_candidate_dt + timedelta(
            days=HOME_WINDOW_DAYS
        )
        chosen = [
            info
            for info in candidates
            if first_candidate_dt <= info["scheduled_dt"] <= next_end_dt
        ]
        chosen_sorted = sorted(
            chosen,
            key=lambda info: (
                info["scheduled_dt"],
                info["match_id"],
            ),
        )
        seen_ids: set[str] = set()
        match_ids = []
        for info in chosen_sorted:
            if info["match_id"] not in seen_ids:
                seen_ids.add(info["match_id"])
                match_ids.append(info["match_id"])
    else:
        mode = "empty"
        match_ids = []
    home = {
        "window_days": HOME_WINDOW_DAYS,
        "window_start": generated_at,
        "window_end": window_end_dt.isoformat(timespec="seconds"),
        "mode": mode,
        "match_ids": match_ids,
    }
    stats = {
        "events": len(events),
        "current": sum(1 for e in events if e["status"] == "current"),
        "upcoming": sum(
            1 for e in events if e["status"] == "upcoming"
        ),
        "completed": sum(
            1 for e in events if e["status"] == "completed"
        ),
        "unresolved": sum(
            1 for e in events if e["event_id"] is None
        ),
        "home_mode": mode,
        "home_fixtures": len(match_ids),
    }
    return annotated_fixtures, annotated_results, events, home, stats
