"""Map-pool + era configuration (roadmap M0).

The active map pool rotates, and this file is the *only* place that
rotation is declared. ``config.json`` holds the data; this module
loads and validates it; every downstream consumer (M7 scrape driver,
M13 map win rates, M25 veto simulator, M27/M28 conditional logit)
reads the pool from here.

Evidence that the pool rotates, already in the repo: the Stage 2 W1
fixture (``tests/fixtures/match_page.html``) vetoes a pool containing
Breeze and no Abyss — not the current pool. Live event pages confirm
the v1 window (VCT 2026 EMEA Stage 1 + Stage 2) straddles *four* pools:

- 2026-s1-bind    (Mar 31-May 1):   Bind-era pool, Stage 1 group stage
- 2026-s1-ascent  (May 2-Jul 14):   Ascent replaces Bind, Stage 1 playoffs
- 2026-s2-breeze  (Jul 15-Aug 16):  Summit/Sunset-era pool, Stage 2 group
- 2026-abyss      (Aug 17-...):     Abyss replaces Breeze (current pool)

Design rules:

- **Fail loudly at load time.** A wrong pool silently corrupts every
  downstream feature, so any invalid ``config.json`` raises
  :class:`ConfigError` here rather than surfacing later as wrong data.
- **Score each match against the pool live at its date.** Use
  :meth:`Config.era_as_of`; era windows are half-open ``[start, end)``
  and ``end=None`` means open-ended. A date with no matching era
  raises :class:`ConfigError` — a match from outside the configured
  window must not silently inherit today's pool. Dates and era
  boundaries are UTC calendar dates: ``Match.date`` is naive UTC and
  an aware ``datetime`` is converted to UTC before deciding its era.
- **Validation is wall-clock independent by default.** ``load_config``
  checks ``active_era`` against an explicit ``as_of`` date only; with
  ``as_of=None`` no "covers today" check runs, so archived configs
  load for backtesting and pre-registering the next rotation does not
  break a nightly run at midnight.
- This module imports nothing from ``scraper/`` and ``scraper/`` must
  not import it: parsers stay pure and fixture-testable.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Optional, Union

# Default config location: <project root>/config.json
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"

_PATH_T = Union[str, Path, None]

# Valid event-scope names: the same character rule pipeline.sh applies
# to version directory names, and never "." or "..".
_SCOPE_NAME_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._-]*$")

# The event regions a scoped dataset may tag its events with (M47.1a
# D4): the four league regions plus international for Masters/Champions.
SCOPE_REGIONS = frozenset(
    {"emea", "americas", "pacific", "china", "international"}
)


class ConfigError(Exception):
    """A config.json file failed validation, or a query has no answer.

    Mirrors the ``VlrError`` convention in ``scraper.vlr``: fail
    loudly rather than returning a silently wrong pool.
    """


def normalize_map_name(name: str) -> str:
    """Normalise a map name: strip and collapse whitespace, title-case.

    vlr.gg markup mixes cases (the fixtures contain both ``Sunset``
    and ``sunset``); comparisons always go through this. Non-strings
    are rejected rather than coerced, so a missing scraped name cannot
    silently become a map literally called ``'None'``.

    Args:
        name: The raw map name to normalise. Must be a ``str``.

    Returns:
        The normalised name: leading/trailing whitespace stripped,
        internal runs of whitespace collapsed to single spaces, and
        the result title-cased (e.g. ``"  sunset "`` -> ``"Sunset"``).

    Raises:
        ConfigError: If ``name`` is not a ``str`` (a non-string is
            never coerced, only rejected).
    """
    if not isinstance(name, str):
        raise ConfigError(
            f"normalize_map_name expects a string, got "
            f"{type(name).__name__}: {name!r}"
        )
    return " ".join(name.split()).title()


def _parse_iso_date(value, era_name: str, field: str) -> date:
    """Parse and validate one ISO-8601 date field of an era entry.

    Args:
        value: The raw value read from ``config.json`` for this field.
            Must be a non-empty ``str`` in ``YYYY-MM-DD`` format.
        era_name: Name of the era this field belongs to, used only to
            make error messages identify which era is malformed.
        field: Name of the field being parsed (``"start"`` or
            ``"end"``), used only to make error messages specific.

    Returns:
        The parsed ``date``.

    Raises:
        ConfigError: If ``value`` is not a non-empty string, or is a
            string that does not parse as an ISO-8601 date.
    """
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(
            f"era {era_name!r}: {field} must be an ISO date string "
            f"(YYYY-MM-DD), got {value!r}"
        )
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ConfigError(
            f"era {era_name!r}: {field} is not a valid ISO date: {value!r}"
        ) from exc


def _normalize_pool(pool, era_name: str) -> tuple[str, ...]:
    """Validate and normalise one era's ``map_pool`` list.

    Every entry is passed through :func:`normalize_map_name`, and the
    result is checked for post-normalisation duplicates (e.g.
    ``"Sunset"`` and ``"sunset"`` colliding into the same map).

    Args:
        pool: The raw ``map_pool`` value read from ``config.json`` for
            this era. Must be a non-empty ``list`` of ``str``.
        era_name: Name of the era this pool belongs to, used only to
            make error messages identify which era is malformed.

    Returns:
        A ``tuple`` of normalised map names, in the same order as
        ``pool``, with no duplicates.

    Raises:
        ConfigError: If ``pool`` is not a non-empty list, if any entry
            is not a string, if an entry normalises to an empty
            string, or if two entries normalise to the same name.
    """
    if not isinstance(pool, list) or len(pool) == 0:
        raise ConfigError(
            f"era {era_name!r}: map_pool must be a non-empty list of map names"
        )
    seen: set[str] = set()
    normalized = []
    for entry in pool:
        if not isinstance(entry, str):
            raise ConfigError(
                f"era {era_name!r}: map_pool entry must be a string, "
                f"got {type(entry).__name__}: {entry!r}"
            )
        name = normalize_map_name(entry)
        if not name:
            raise ConfigError(
                f"era {era_name!r}: map_pool entry is empty after normalisation: {entry!r}"
            )
        if name in seen:
            raise ConfigError(
                f"era {era_name!r}: duplicate map in pool after normalisation: {name!r}"
            )
        seen.add(name)
        normalized.append(name)
    return tuple(normalized)


@dataclass(frozen=True)
class Era:
    """A map-pool era: the pool that was live between ``start`` and ``end``.

    Windows are half-open: the era covers ``start <= d < end``, and
    ``end=None`` means open-ended. ``map_pool`` is stored already
    normalised (see :func:`normalize_map_name`).
    """

    name: str
    start: date
    end: Optional[date]
    map_pool: tuple[str, ...]

    def contains_map(self, name: str) -> bool:
        """Check whether a map is in this era's pool.

        Args:
            name: The map name to check. Normalised via
                :func:`normalize_map_name` before comparison, so case
                and whitespace differences do not affect the result.

        Returns:
            ``True`` if the normalised ``name`` is in ``self.map_pool``,
            ``False`` otherwise.

        Raises:
            ConfigError: If ``name`` is not a ``str`` (propagated from
                :func:`normalize_map_name`).
        """
        return normalize_map_name(name) in self.map_pool


@dataclass(frozen=True)
class ScopeEvent:
    """One event belonging to an ``event_scopes`` version (M47.1a).

    Attributes:
        id: Positive vlr.gg event id (never a ``bool``).
        name: Stripped event name exactly as the match-page header
            carries it; this is the materialisation allowlist key.
        region: One of :data:`SCOPE_REGIONS` (an event attribute, not a
            team's home region).
        url: Validated absolute vlr.gg event-matches URL containing
            ``/event/matches/<id>/``.
    """

    id: int
    name: str
    region: str
    url: str


@dataclass(frozen=True)
class EventScope:
    """A named, isolated dataset scope (M47.1a).

    An event scope owns its own SQLite cache file and an explicit event
    allowlist, so materialising it can never pick up matches outside
    its events and its scrape can never pollute the default cache.

    Attributes:
        name: The scope key, which is also the ``data/<version>``
            directory name.
        cache_db: Resolved absolute path of the scope's SQLite cache
            database, never the default scrape cache.
        events: The configured events in config order (non-empty).
        tracked_events_version: Optional event-registry policy version
            whose selected events are added to this scope (P37). When
            ``None`` the scope is seed-only (e.g. ``world2026``).
        exclude_showmatches: When ``True``, materialising this scope
            drops completed matches whose ``series_stage`` starts with
            ``"showmatch"`` (M47a). Defaults to ``False``.
    """

    name: str
    cache_db: Path
    events: tuple[ScopeEvent, ...]
    tracked_events_version: str | None = None
    exclude_showmatches: bool = False

    def event_urls(self) -> tuple[str, ...]:
        """Return the event-matches URLs of this scope in config order.

        Returns:
            A tuple of the ``url`` strings of every configured event,
            in the order they appear in ``config.json``.

        Raises:
            Nothing.
        """
        return tuple(event.url for event in self.events)

    def region_by_event_name(self) -> dict[str, str]:
        """Map every configured event name to its configured region.

        Returns:
            A dict keyed by event ``name`` with each event's ``region``
            string as the value, in config order.

        Raises:
            Nothing.
        """
        return {event.name: event.region for event in self.events}

    def event_names(self) -> tuple[str, ...]:
        """Return the configured event names in config order.

        Returns:
            A tuple of the event ``name`` strings used as the
            materialisation allowlist.

        Raises:
            Nothing.
        """
        return tuple(event.name for event in self.events)


@dataclass(frozen=True)
class Config:
    """Validated project configuration loaded from ``config.json``."""

    region: str
    eras: tuple[Era, ...]
    active_era: Era
    event_urls: tuple[str, ...]
    fixture_event_urls: tuple[str, ...] = ()
    history_event_urls: tuple[str, ...] = ()
    dataset_scopes: Mapping[str, date] = MappingProxyType({})
    event_scopes: Mapping[str, EventScope] = MappingProxyType({})

    def era_as_of(self, d: date) -> Era:
        """Find the era whose window contains a given date.

        This is what lets a 2026-07-15 match be scored against the
        pool that was live then rather than today's. Era boundaries
        are half-open (``start <= d < end``), so a date exactly on an
        era's ``start`` belongs to that era, not the previous one.

        Args:
            d: The date to resolve to an era. May be a ``date`` or a
                ``datetime``. Era boundaries and ``Match.date``
                (``scraper.models``) are UTC calendar dates: a naive
                ``datetime`` is treated as already UTC and narrowed to
                its UTC date; a timezone-aware ``datetime`` is
                converted to UTC first. Either way, the UTC calendar
                date is what decides the era.

        Returns:
            The :class:`Era` whose ``[start, end)`` window contains
            ``d``.

        Raises:
            ConfigError: If ``d`` is not a ``date``/``datetime`` (e.g.
                ``None`` for an upcoming match, or a string) — raised
                here rather than letting an opaque ``TypeError``
                propagate. Also raised if ``self.eras`` is empty, or
                if no configured era's window covers ``d``.
        """
        if not isinstance(d, date):
            raise ConfigError(
                f"era_as_of expects a date or datetime, got "
                f"{type(d).__name__}: {d!r}"
            )
        if isinstance(d, datetime):
            if d.tzinfo is not None:
                d = d.astimezone(timezone.utc)
            d = d.date()
        if not self.eras:
            raise ConfigError(
                "no eras configured; cannot resolve a date to an era"
            )
        for era in self.eras:
            if era.start <= d and (era.end is None or d < era.end):
                return era
        raise ConfigError(
            f"no era covers {d.isoformat()}; eras span "
            f"{self.eras[0].start.isoformat()}.."
            f"{self.eras[-1].end.isoformat() if self.eras[-1].end else 'open'}"
        )

    def is_active_map(self, name: str) -> bool:
        """Check whether a map is in the pool live today.

        Derived from :meth:`era_as_of` at call time rather than from the
        frozen ``active_era`` field, so a long-running process (a looped
        scrape driver, a notebook kernel) that crosses a rotation
        midnight keeps answering from the pool that actually covers
        today instead of the one it started with.

        Args:
            name: The map name to check (any case/whitespace).

        Returns:
            ``True`` if ``name`` is in the pool of the era covering
            today's date, ``False`` otherwise.

        Raises:
            ConfigError: If no configured era covers today's date, or
                if ``name`` is not a ``str`` (propagated from
                :meth:`era_as_of` / :func:`normalize_map_name`).
        """
        return self.era_as_of(date.today()).contains_map(name)


def _normalize_event_urls(
    raw, key_name: str, *, allow_empty: bool
) -> tuple[str, ...]:
    """Validate and normalise an event-URL list from ``config.json``.

    Shared by the ``event_urls`` and ``fixture_event_urls`` rules so
    the per-entry validation (absolute ``https://www.vlr.gg/event/``
    prefix, string type, no duplicates) lives in exactly one place.
    ``event_urls`` requires at least one entry (the training scrape
    needs somewhere to start); ``fixture_event_urls`` may be absent or
    empty (off-season is a real state), which is the one behavioural
    difference the ``allow_empty`` flag encodes.

    Args:
        raw: The raw value read from ``config.json`` for this key.
            Must be a ``list`` (and, when ``allow_empty`` is False,
            non-empty).
        key_name: The config key being validated (``"event_urls"`` or
            ``"fixture_event_urls"``), used only to make error
            messages name the offending key.
        allow_empty: When ``True``, an empty list is valid and yields
            ``()``; when ``False``, an empty list raises.

    Returns:
        A ``tuple`` of the validated URL strings, in list order, with
        no duplicates.

    Raises:
        ConfigError: If ``raw`` is not a list (or is empty when
            ``allow_empty`` is False), if any entry is not a string or
            does not start with ``https://www.vlr.gg/event/``, or if
            two entries are identical.
    """
    if not isinstance(raw, list) or (len(raw) == 0 and not allow_empty):
        if allow_empty:
            raise ConfigError(f"{key_name} must be a list")
        raise ConfigError(f"{key_name} must be a non-empty list")
    seen: set[str] = set()
    normalized: list[str] = []
    for entry in raw:
        if not isinstance(entry, str) or not entry.startswith(
            "https://www.vlr.gg/event/"
        ):
            raise ConfigError(
                f"{key_name} entry must be an absolute vlr.gg event URL "
                f"starting with https://www.vlr.gg/event/: {entry!r}"
            )
        if entry in seen:
            raise ConfigError(f"duplicate {key_name} entry: {entry!r}")
        seen.add(entry)
        normalized.append(entry)
    return tuple(normalized)


def _normalize_dataset_scopes(raw) -> dict[str, date]:
    """Validate and normalise the optional ``dataset_scopes`` mapping.

    ``dataset_scopes`` pins a version to an inclusive ``from`` date
    floor (M43c D3): a version with an entry materialises only
    completed matches dated on or after that floor, so a cache that
    later gains 2024/25 history can never silently change the v1
    dataset. The key is additive and optional — an absent or empty
    mapping keeps the pre-M43c behaviour (every cached completed
    match, no floor).

    Args:
        raw: The raw ``dataset_scopes`` value read from
            ``config.json``. Must be a JSON object mapping a non-empty
            version name to an object with a single ISO-8601 ``from``
            date (extra keys are ignored so a future field can be
            added without breaking older configs).

    Returns:
        A ``dict`` mapping each version name to its parsed ``date``
        floor, in the order the entries appeared in ``raw``.

    Raises:
        ConfigError: If ``raw`` is not a dict; if a version name is
            not a non-empty string; if a scope entry is not an object;
            or if its ``from`` field is not a parseable ISO-8601 date.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(
            "dataset_scopes must be a JSON object mapping version "
            f"names to scope objects, got {type(raw).__name__}"
        )
    scopes: dict[str, date] = {}
    for version, entry in raw.items():
        if not isinstance(version, str) or not version.strip():
            raise ConfigError(
                "dataset_scopes version name must be a non-empty "
                f"string, got {version!r}"
            )
        if not isinstance(entry, dict):
            raise ConfigError(
                f"dataset_scopes[{version!r}] must be an object, got "
                f"{type(entry).__name__}"
            )
        if "from" not in entry:
            raise ConfigError(
                f"dataset_scopes[{version!r}] is missing required "
                "key: 'from'"
            )
        scopes[version] = _parse_iso_date(
            entry["from"], f"dataset_scopes[{version!r}]", "from"
        )
    return scopes


def _normalize_event_scopes(raw, dataset_scopes) -> dict[str, EventScope]:
    """Validate and normalise the optional ``event_scopes`` mapping.

    An event scope (M47.1a) is an isolated dataset version: it owns its
    own SQLite cache file and an explicit event-name allowlist, and
    each event carries the region tag materialised onto its matches.
    The key is optional — absent or empty yields ``{}`` so configs
    written before M47.1a keep loading unchanged.

    Args:
        raw: The raw ``event_scopes`` value read from ``config.json``.
            Must be a JSON object mapping a scope name to an object
            with ``cache_db`` (a non-empty relative path string) and
            ``events`` (a non-empty list of objects with exactly the
            keys ``id``, ``name``, ``region`` and ``url``), and
            optionally a non-empty string ``tracked_events_version`` and
            a boolean ``exclude_showmatches`` (default ``False``).
        dataset_scopes: The already-normalised ``dataset_scopes``
            mapping of version-name floors; a scope name may not
            collide with one of those keys (D9).

    Returns:
        A ``dict`` mapping each scope name to its validated
        :class:`EventScope`, in the order the entries appeared in
        ``raw``.

    Raises:
        ConfigError: If ``raw`` is not a dict; if a scope name is not
            a non-empty string matching the version-name pattern (or
            is ``"."``/``".."``) or collides with ``dataset_scopes``;
            if ``cache_db`` is missing, not a relative path string,
            resolves to the default scrape cache, or is shared by two
            scopes; if a scope object has an unknown key, or
            ``tracked_events_version`` is not a non-empty string, or
            ``exclude_showmatches`` is present but not a JSON boolean;
            or if ``events`` is empty/malformed, has missing or extra
            keys, a
            non-positive/bool id, a blank name, an unknown region, a
            URL that fails the event-URL rule or lacks
            ``/event/matches/<id>/``, or a duplicate id, name or URL
            within one scope.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(
            "event_scopes must be a JSON object mapping scope names to "
            f"scope objects, got {type(raw).__name__}"
        )
    if not raw:
        return {}
    root = DEFAULT_CONFIG_PATH.parent
    default_cache = (root / "cache" / "vlr_cache.sqlite3").resolve()
    seen_cache_dbs: dict[Path, str] = {}
    scopes: dict[str, EventScope] = {}
    for scope_name, entry in raw.items():
        if (
            not isinstance(scope_name, str)
            or not scope_name
            or scope_name in {".", ".."}
            or not _SCOPE_NAME_RE.match(scope_name)
        ):
            raise ConfigError(
                "event_scopes scope name must be a non-empty string "
                f"matching {_SCOPE_NAME_RE.pattern!r} and not '.' or '..'; "
                f"got {scope_name!r}"
            )
        prefix = f"event_scopes[{scope_name!r}]"
        if scope_name in dataset_scopes:
            raise ConfigError(
                f"{prefix}: name collides with dataset_scopes; a scoped "
                "version must not also have a dataset_scopes floor"
            )
        if not isinstance(entry, dict):
            raise ConfigError(
                f"{prefix} must be an object, got {type(entry).__name__}"
            )
        allowed_scope_keys = {
            "cache_db", "events", "tracked_events_version",
            "exclude_showmatches",
        }
        unknown_scope_keys = set(entry) - allowed_scope_keys
        if unknown_scope_keys:
            raise ConfigError(
                f"{prefix} has unexpected field(s): "
                f"{sorted(unknown_scope_keys)}"
            )
        tracked_raw = entry.get("tracked_events_version")
        if tracked_raw is not None and (
            not isinstance(tracked_raw, str) or not tracked_raw.strip()
        ):
            raise ConfigError(
                f"{prefix}.tracked_events_version must be a non-empty "
                f"string, got {tracked_raw!r}"
            )
        tracked_version = (
            tracked_raw.strip() if tracked_raw is not None else None
        )
        exclude_raw = entry.get("exclude_showmatches", False)
        if not isinstance(exclude_raw, bool):
            raise ConfigError(
                f"{prefix}.exclude_showmatches must be a JSON boolean "
                f"(true/false), got {exclude_raw!r}"
            )
        cache_raw = entry.get("cache_db")
        if not isinstance(cache_raw, str) or not cache_raw.strip():
            raise ConfigError(
                f"{prefix}.cache_db must be a non-empty relative path "
                f"string, got {cache_raw!r}"
            )
        cache_candidate = Path(cache_raw.strip())
        if cache_candidate.is_absolute():
            raise ConfigError(
                f"{prefix}.cache_db must be a relative path, got "
                f"{cache_raw!r}"
            )
        cache_db = (root / cache_candidate).resolve()
        if cache_db == default_cache:
            raise ConfigError(
                f"{prefix}.cache_db resolves to the default scrape cache "
                f"({default_cache}); event scopes need their own cache"
            )
        if cache_db in seen_cache_dbs:
            raise ConfigError(
                f"{prefix}.cache_db shares a database with "
                f"event_scopes[{seen_cache_dbs[cache_db]!r}]: {cache_db}"
            )
        seen_cache_dbs[cache_db] = scope_name
        events_raw = entry.get("events")
        if not isinstance(events_raw, list) or not events_raw:
            raise ConfigError(
                f"{prefix}.events must be a non-empty list"
            )
        events: list[ScopeEvent] = []
        seen_ids: set[int] = set()
        seen_names: set[str] = set()
        seen_urls: set[str] = set()
        expected_keys = {"id", "name", "region", "url"}
        for index, event_raw in enumerate(events_raw):
            eprefix = f"{prefix}.events[{index}]"
            if not isinstance(event_raw, dict):
                raise ConfigError(
                    f"{eprefix} must be an object, got "
                    f"{type(event_raw).__name__}"
                )
            keys = set(event_raw)
            missing = expected_keys - keys
            if missing:
                raise ConfigError(
                    f"{eprefix} is missing required field(s): "
                    f"{sorted(missing)}"
                )
            extra = keys - expected_keys
            if extra:
                raise ConfigError(
                    f"{eprefix} has unexpected field(s): {sorted(extra)}"
                )
            event_id = event_raw["id"]
            if (
                isinstance(event_id, bool)
                or not isinstance(event_id, int)
                or event_id <= 0
            ):
                raise ConfigError(
                    f"{eprefix}.id must be a positive int (not bool), "
                    f"got {event_id!r}"
                )
            name_raw = event_raw["name"]
            if not isinstance(name_raw, str) or not name_raw.strip():
                raise ConfigError(
                    f"{eprefix}.name must be a non-empty stripped string, "
                    f"got {name_raw!r}"
                )
            name = name_raw.strip()
            region = event_raw["region"]
            if not isinstance(region, str) or region not in SCOPE_REGIONS:
                raise ConfigError(
                    f"{eprefix}.region must be one of "
                    f"{sorted(SCOPE_REGIONS)}, got {region!r}"
                )
            url_field = f"{eprefix}.url"
            url = _normalize_event_urls(
                [event_raw["url"]], url_field, allow_empty=False
            )[0]
            if f"/event/matches/{event_id}/" not in url:
                raise ConfigError(
                    f"{url_field} must contain /event/matches/{event_id}/; "
                    f"got {url!r}"
                )
            if event_id in seen_ids:
                raise ConfigError(
                    f"{eprefix}.id duplicates another event id in "
                    f"{prefix}: {event_id}"
                )
            if name in seen_names:
                raise ConfigError(
                    f"{eprefix}.name duplicates another event name in "
                    f"{prefix}: {name!r}"
                )
            if url in seen_urls:
                raise ConfigError(
                    f"{eprefix}.url duplicates another event url in "
                    f"{prefix}: {url!r}"
                )
            seen_ids.add(event_id)
            seen_names.add(name)
            seen_urls.add(url)
            events.append(
                ScopeEvent(id=event_id, name=name, region=region, url=url)
            )
        scopes[scope_name] = EventScope(
            name=scope_name,
            cache_db=cache_db,
            events=tuple(events),
            tracked_events_version=tracked_version,
            exclude_showmatches=exclude_raw,
        )
    return scopes


def load_config(path: _PATH_T = None, as_of: Optional[date] = None) -> Config:
    """Load, parse and validate ``config.json`` into a :class:`Config`.

    Reads the JSON file at ``path``, then runs it through ten
    validation rules in order (required keys present; each era has a
    non-empty, duplicate-free map pool; each era's dates parse and
    ``end`` is strictly after ``start``; era windows are contiguous
    and non-overlapping with at most one open-ended era; ``active_era``
    names a real era, optionally checked against ``as_of``;
    ``event_urls`` is a non-empty list of unique absolute vlr.gg event
    URLs; and ``fixture_event_urls``, when present, is a possibly-empty
    list of unique absolute vlr.gg event URLs; ``history_event_urls``,
    when present, is a possibly-empty list of unique absolute vlr.gg
    event URLs; ``dataset_scopes``, when present, maps non-empty version
    names to an inclusive ISO-8601 ``from`` date floor). Any rule
    failing raises :class:`ConfigError` immediately — this function
    never returns a partially-valid ``Config``.

    Args:
        path: Path to the config JSON file. ``None`` (the default)
            falls back to the module-level ``DEFAULT_CONFIG_PATH``
            (``<project root>/config.json``). Accepts ``str | Path |
            None`` so tests can point it at a temp file.
        as_of: The date (or datetime) against which the "active_era
            covers this date" check runs. When ``None`` (the default)
            that check is skipped entirely: loading is wall-clock
            independent, so an archived config loads for backtesting
            and a config that pre-declares the next rotation does not
            start failing at midnight. Pass ``as_of`` (e.g.
            ``date.today()``) when you specifically want to assert the
            declared ``active_era`` is current for that date.

    Returns:
        A fully validated :class:`Config`, with ``eras`` sorted by
        start date and all map names normalised.

    Raises:
        ConfigError: If the file cannot be read or decoded, if the
            JSON root is not an object, if any required key is
            missing, if any era's dates/map pool are malformed, if era
            windows overlap or have gaps, if more than one era is
            open-ended, if ``active_era`` does not name a configured
            era, if ``as_of`` is given and is not a
            ``date``/``datetime`` or does not fall within
            ``active_era``'s window, or if ``event_urls`` is empty,
            malformed, or contains duplicates; or if
            ``fixture_event_urls`` is malformed (not a list, a non-vlr
            / non-``/event/`` URL, or a duplicate entry).
    """
    if path is None:
        path = DEFAULT_CONFIG_PATH
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        # OSError: unreadable/missing file. ValueError: JSONDecodeError
        # and UnicodeDecodeError (a stray non-UTF-8 byte from an editor
        # saving UTF-16 or Latin-1) both subclass it.
        raise ConfigError(f"could not read config file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(
            f"config root must be a JSON object, got {type(raw).__name__}"
        )

    # Rule 1: required keys present.
    required = {"region", "active_era", "eras", "event_urls"}
    missing = required - raw.keys()
    if missing:
        raise ConfigError(f"config missing required key(s): {sorted(missing)}")

    region = raw["region"]
    if not isinstance(region, str) or not region.strip():
        raise ConfigError("region must be a non-empty string")
    region = region.strip().lower()

    # Rule 1: eras non-empty.
    eras_raw = raw["eras"]
    if not isinstance(eras_raw, list) or len(eras_raw) == 0:
        raise ConfigError("eras must be a non-empty list")

    eras: list[Era] = []
    seen_names: set[str] = set()
    for i, entry in enumerate(eras_raw):
        if not isinstance(entry, dict):
            raise ConfigError(f"eras[{i}] must be an object, got {type(entry).__name__}")
        era_missing = {"name", "start", "end", "map_pool"} - entry.keys()
        if era_missing:
            raise ConfigError(f"eras[{i}] missing required key(s): {sorted(era_missing)}")

        name = entry["name"]
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"eras[{i}] name must be a non-empty string")
        name = name.strip()
        if name in seen_names:
            raise ConfigError(f"duplicate era name: {name!r}")
        seen_names.add(name)

        # Rule 3: start parses as ISO date; end null or strictly after start.
        start = _parse_iso_date(entry["start"], name, "start")
        end = None if entry["end"] is None else _parse_iso_date(entry["end"], name, "end")
        if end is not None and end <= start:
            raise ConfigError(
                f"era {name!r}: end ({end.isoformat()}) must be strictly after "
                f"start ({start.isoformat()})"
            )

        # Rule 2: non-empty pool, no duplicates after normalisation.
        pool = _normalize_pool(entry["map_pool"], name)

        eras.append(Era(name=name, start=start, end=end, map_pool=pool))

    # Rule 4: windows do not overlap and are contiguous (no gaps); at most
    # one era is open-ended — which follows from the loop below, since an
    # open-ended era that is not last would swallow the following era, and
    # the eras are sorted, so at most one can be last.
    eras.sort(key=lambda e: e.start)
    for prev, cur in zip(eras, eras[1:]):
        if prev.end is None:
            raise ConfigError(
                f"era {prev.name!r} is open-ended (end: null) but is not the last "
                f"era; its window swallows {cur.name!r}"
            )
        if cur.start < prev.end:
            raise ConfigError(
                f"era windows overlap: {prev.name!r} [{prev.start.isoformat()}, "
                f"{prev.end.isoformat()}) vs {cur.name!r} [{cur.start.isoformat()}, ...)"
            )
        if cur.start > prev.end:
            raise ConfigError(
                f"era windows have a gap: {prev.name!r} ends {prev.end.isoformat()} "
                f"but {cur.name!r} starts {cur.start.isoformat()}"
            )

    # Rule 5: active_era names an era that exists.
    active_name = raw["active_era"]
    if not isinstance(active_name, str) or not active_name.strip():
        raise ConfigError("active_era must be a non-empty string naming an era")
    active = next((e for e in eras if e.name == active_name.strip()), None)
    if active is None:
        raise ConfigError(
            f"active_era {active_name!r} does not name an era in eras: "
            f"{[e.name for e in eras]}"
        )

    # Rule 5 (cont.): when as_of is given, active_era must be the era
    # covering it, so a stale pointer fails here instead of silently
    # serving a retired pool. Opt-in by design: a config valid for
    # backtesting (or pre-declaring the next rotation) must not start
    # failing at a future midnight, so with as_of=None no wall-clock
    # check runs.
    if as_of is not None:
        if not isinstance(as_of, date):
            raise ConfigError(
                f"as_of must be a date or datetime, got "
                f"{type(as_of).__name__}: {as_of!r}"
            )
        if isinstance(as_of, datetime):
            if as_of.tzinfo is not None:
                as_of = as_of.astimezone(timezone.utc)
            as_of = as_of.date()
        covering = next(
            (e for e in eras if e.start <= as_of and (e.end is None or as_of < e.end)),
            None,
        )
        if covering is None:
            raise ConfigError(
                f"no era covers {as_of.isoformat()}; eras are stale: "
                f"{[e.name for e in eras]}"
            )
        if active is not covering:
            raise ConfigError(
                f"active_era {active_name!r} does not cover "
                f"{as_of.isoformat()}; the era covering it is {covering.name!r}"
            )

    # Rule 6: non-empty event_urls, all absolute vlr.gg URLs with /event/.
    event_urls = _normalize_event_urls(
        raw["event_urls"], "event_urls", allow_empty=False
    )

    # Rule 7: optional fixture_event_urls (D4, P17). Absent or empty is
    # valid (off-season); otherwise the same per-entry rules as
    # event_urls apply, keyed under the new key name.
    fixture_event_urls = _normalize_event_urls(
        raw.get("fixture_event_urls", []),
        "fixture_event_urls",
        allow_empty=True,
    )

    # Rule 8: optional history_event_urls (M43c D1). Absent or empty is
    # valid (the opt-in history scrape is off by default); otherwise the
    # same per-entry rules as event_urls apply.
    history_event_urls = _normalize_event_urls(
        raw.get("history_event_urls", []),
        "history_event_urls",
        allow_empty=True,
    )

    # Rule 9: optional dataset_scopes (M43c D3). Absent or empty is
    # valid; otherwise each version pins an inclusive date floor.
    dataset_scopes = MappingProxyType(
        _normalize_dataset_scopes(raw.get("dataset_scopes"))
    )

    # Rule 10: optional event_scopes (M47.1a). Absent or empty is
    # valid; otherwise each scope has its own cache and event allowlist.
    event_scopes = MappingProxyType(
        _normalize_event_scopes(raw.get("event_scopes"), dataset_scopes)
    )

    return Config(
        region=region,
        eras=tuple(eras),
        active_era=active,
        event_urls=event_urls,
        fixture_event_urls=fixture_event_urls,
        history_event_urls=history_event_urls,
        dataset_scopes=dataset_scopes,
        event_scopes=event_scopes,
    )


# Module-level convenience: from config import ACTIVE
#
# Lazy on purpose (PEP 562 module __getattr__): an eager load would make a
# bad config.json abort ``import config`` — and with it pytest collection
# of tests/test_config.py, the very tests written to assert that invalid
# configs raise cleanly. The ConfigError instead surfaces on first ACTIVE
# *use*, still "at load time" from any consumer's point of view.
_ACTIVE: Optional[Config] = None


def __getattr__(name: str) -> Config:
    """Module-level attribute hook implementing lazy ``config.ACTIVE``.

    PEP 562 hook: Python calls this only when a normal attribute
    lookup on the module fails, i.e. only for ``config.ACTIVE`` here.
    The config is loaded (via :func:`load_config`) on first access and
    cached in the module-level ``_ACTIVE`` global for subsequent
    accesses, so a bad ``config.json`` fails at first *use* of
    ``ACTIVE`` rather than aborting ``import config`` (which would also
    break pytest collection of tests asserting that invalid configs
    raise cleanly).

    Args:
        name: The attribute name Python failed to find on this module.

    Returns:
        The cached (or newly loaded) :class:`Config` when
        ``name == "ACTIVE"``.

    Raises:
        AttributeError: If ``name`` is anything other than
            ``"ACTIVE"``.
        ConfigError: If ``name == "ACTIVE"`` and ``config.json`` fails
            validation (propagated from :func:`load_config`).
    """
    if name == "ACTIVE":
        global _ACTIVE
        if _ACTIVE is None:
            _ACTIVE = load_config()
        return _ACTIVE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
