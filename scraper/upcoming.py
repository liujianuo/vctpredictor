"""Resolve scheduled (upcoming) vlr.gg matches into P5-shaped fixtures.

P17's scraper half. It reuses the pure match-page parser
(:func:`scraper.vlr.parse_match`) and the event-listing parser
(:func:`scraper.vlr.parse_event_match_links`) already exercised against
saved fixtures, but deliberately does **not** use the M7 page/match
caches: an upcoming page is transient (schedules move, TBD slots
resolve, and once played it becomes a completed match), so caching it
would poison the completed-match scraper later. Every fetch goes through
``vlr.fetch_page(url, use_cache=False)``.

The resolver produces *raw* fixtures in exactly the D2/D3 record shape
``drivers.export_predictions.read_fixtures`` already accepts, plus three
carry-through extras (``team_a_name``, ``team_b_name``, ``url``) that
D2 ignores. It applies no time filter and no team/corpus filter — both
belong to P18/export (decision D5).

This module imports only ``scraper.vlr``, ``scraper.models`` and stdlib.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from urllib.robotparser import RobotFileParser

from scraper import vlr
from scraper.models import Match

logger = logging.getLogger(__name__)


class ExclusionReason:
    """String constants for the five scraper-level exclusion reasons (D6).

    Each excluded match is logged at INFO with its match id and one of
    these reasons, and the same reason keys the per-run ``excluded``
    tally in :class:`UpcomingRun`. A string constant (not an ``Enum``)
    keeps the values directly usable as dict keys and log tokens.
    """

    NOT_UPCOMING = "not_upcoming"
    NO_SCHEDULED_TIME = "no_scheduled_time"
    TBD_TEAM = "tbd_team"
    SAME_TEAM = "same_team"
    UNSUPPORTED_FORMAT = "unsupported_format"


# The five reasons in the order D6 requires them to be checked. Keeping
# the order here (rather than re-deriving it from the class) makes the
# first-failing-rule-wins contract in :func:`match_to_fixture` explicit.
_EXCLUSION_ORDER = (
    ExclusionReason.NOT_UPCOMING,
    ExclusionReason.NO_SCHEDULED_TIME,
    ExclusionReason.TBD_TEAM,
    ExclusionReason.SAME_TEAM,
    ExclusionReason.UNSUPPORTED_FORMAT,
)

# The series formats the export can consume (D3/D6). Bo5 is kept even
# though its data is not validated yet: P5 derives the
# ``bo5_unvalidated`` flag downstream.
_SUPPORTED_BEST_OF = {"Bo1", "Bo3", "Bo5"}

# P42 D16 incremental-fetch policy constants.
INCREMENTAL_EMPTY_LISTING_HOURS = 6
INCREMENTAL_HOT_HOURS = 3
INCREMENTAL_MAX_AGE_HOURS = 24


@dataclass(frozen=True)
class UpcomingFixture:
    """One scheduled match converted to the D7 wire record shape.

    The six required D2 keys are ``match_id``, ``event``,
    ``scheduled_at``, ``best_of``, ``team_a_id`` and ``team_b_id``;
    the three extras (``team_a_name``, ``team_b_name``, ``url``) are
    safe to carry through because D2 ignores unknown keys, and they
    make a schedule diff human-readable.

    Attributes:
        match_id: The numeric vlr.gg match id as a string.
        event: The event display name (``Match.event_name``).
        scheduled_at: The naive-UTC scheduled start time as an
            ISO-8601 string with second precision (``date.isoformat(
            timespec="seconds")``), e.g. ``"2026-08-28T10:00:00"``.
        best_of: The series format (``"Bo1"``/``"Bo3"``/``"Bo5"``).
        team_a_id: Team 1's (left-side) vlr.gg ``team_id`` string.
        team_b_id: Team 2's (right-side) vlr.gg ``team_id`` string.
        team_a_name: Team 1's display name (extra, not a D2 key).
        team_b_name: Team 2's display name (extra, not a D2 key).
        url: The source match page URL (extra, not a D2 key).
        series_stage: The whitespace-normalised vlr series-stage label
            (e.g. ``"Playoffs: Grand Final"``), or ``None`` when
            absent (M47.1d).
    """

    match_id: str
    event: str
    scheduled_at: str
    best_of: str
    team_a_id: str
    team_b_id: str
    team_a_name: str
    team_b_name: str
    url: str
    series_stage: str | None = None

    @classmethod
    def from_record(cls, record: dict) -> UpcomingFixture:
        """Rebuild a fixture from a stored record dict (P42 D16).

        Round-trips :meth:`to_record`; used to reuse an incremental
        outcome without re-fetching the match page.

        Args:
            record: A dict in the :meth:`to_record` shape (the six
                required D2 keys plus the extras and optional
                ``series_stage``).

        Returns:
            The reconstructed :class:`UpcomingFixture`.

        Raises:
            KeyError: If a required record key is missing.
            TypeError: If ``record`` is not a mapping (or is ``None``).
        """
        return cls(
            match_id=record["match_id"],
            event=record["event"],
            scheduled_at=record["scheduled_at"],
            best_of=record["best_of"],
            team_a_id=record["team_a_id"],
            team_b_id=record["team_b_id"],
            team_a_name=record["team_a_name"],
            team_b_name=record["team_b_name"],
            url=record["url"],
            series_stage=record.get("series_stage"),
        )

    def to_record(self) -> dict:
        """Serialize this fixture to the D7 JSON-object record shape.

        Returns:
            A dict with the six required D2 keys first, then the three
            extras and ``"series_stage"`` last (value or JSON
            ``null``), suitable for ``json.dumps`` and for
            ``drivers.export_predictions.parse_fixture_record`` (which
            ignores the extras and reads ``series_stage``).

        Raises:
            Nothing; pure dict construction.
        """
        return {
            "match_id": self.match_id,
            "event": self.event,
            "scheduled_at": self.scheduled_at,
            "best_of": self.best_of,
            "team_a_id": self.team_a_id,
            "team_b_id": self.team_b_id,
            "team_a_name": self.team_a_name,
            "team_b_name": self.team_b_name,
            "url": self.url,
            "series_stage": self.series_stage,
        }


@dataclass(frozen=True)
class TbdFixture:
    """One scheduled TBD-team match captured for the refresh gate (P42).

    vlr.gg lists a bracket slot such as "T1 vs TBD" as an scheduled
    match whose second team has no id yet. The fixture scraper excludes
    such a match from the exportable fixtures (``tbd_team``) but records
    its schedule in the timestamp-free ``tbd_fixtures.json`` sidecar so
    the event-window gate can see a same-day bracket slot.

    Attributes:
        match_id: The numeric vlr.gg match id as a string.
        event: The event display name (``Match.event_name``).
        scheduled_at: The naive-UTC scheduled start time as an ISO-8601
            string with second precision.
    """

    match_id: str
    event: str
    scheduled_at: str

    @classmethod
    def from_record(cls, record: dict) -> TbdFixture:
        """Rebuild a TBD fixture from a stored record dict (P42 D16).

        Round-trips :meth:`to_record`; used to reuse an incremental TBD
        outcome without re-fetching the match page.

        Args:
            record: A dict with ``event``, ``match_id`` and
                ``scheduled_at``.

        Returns:
            The reconstructed :class:`TbdFixture`.

        Raises:
            KeyError: If a required record key is missing.
            TypeError: If ``record`` is not a mapping (or is ``None``).
        """
        return cls(
            match_id=record["match_id"],
            event=record["event"],
            scheduled_at=record["scheduled_at"],
        )

    def to_record(self) -> dict:
        """Serialize this TBD fixture to its sidecar record shape.

        Returns:
            A dict with keys ``event``, ``match_id`` and
            ``scheduled_at`` in that order, suitable for ``json.dumps``.

        Raises:
            Nothing; pure dict construction.
        """
        return {
            "event": self.event,
            "match_id": self.match_id,
            "scheduled_at": self.scheduled_at,
        }


def match_to_fixture(match: Match) -> UpcomingFixture | str:
    """Convert one parsed match to a fixture, or an exclusion reason.

    Applies the five D6 rules in the fixed order recorded in
    :data:`_EXCLUSION_ORDER`; the **first** failing rule's reason is
    returned, so a match that fails several rules is reported under the
    earliest one (e.g. a live match with TBD teams is ``not_upcoming``,
    not ``tbd_team``). A match satisfying all five is converted to an
    :class:`UpcomingFixture`.

    Args:
        match: A parsed :class:`scraper.models.Match` (typically from
            :func:`scraper.vlr.parse_match`).

    Returns:
        An :class:`UpcomingFixture` when the match is an upcoming match
        with a schedule, two distinct non-empty team ids and a
        supported format; otherwise the :class:`ExclusionReason` string
        of the first failing D6 rule.

    Raises:
        Nothing; exclusion is data, not an error, so the reason is
            returned as a string rather than raised.
    """
    if match.status != "upcoming":
        return ExclusionReason.NOT_UPCOMING
    if match.date is None:
        return ExclusionReason.NO_SCHEDULED_TIME
    if not match.team1.team_id or not match.team2.team_id:
        return ExclusionReason.TBD_TEAM
    if match.team1.team_id == match.team2.team_id:
        return ExclusionReason.SAME_TEAM
    if match.best_of not in _SUPPORTED_BEST_OF:
        return ExclusionReason.UNSUPPORTED_FORMAT
    return UpcomingFixture(
        match_id=match.match_id,
        event=match.event_name,
        scheduled_at=match.date.isoformat(timespec="seconds"),
        best_of=match.best_of,
        team_a_id=match.team1.team_id,
        team_b_id=match.team2.team_id,
        team_a_name=match.team1.name,
        team_b_name=match.team2.name,
        url=match.url,
        series_stage=match.series_stage,
    )


@dataclass
class UpcomingRun:
    """The result of one upcoming-fixture resolution run.

    Attributes:
        fixtures: The converted :class:`UpcomingFixture` objects,
            de-duplicated by ``match_id`` (first occurrence wins across
            events) and sorted by ``(scheduled_at, match_id)`` so file
            diffs are deterministic.
        excluded: A ``reason -> match ids`` mapping for matches
            dropped by the D6 scraper-level rules (see
            :class:`ExclusionReason`). Each reason key is present only
            when at least one match was excluded for it.
        failed_events: Event URLs whose fetch or parse failed with a
            member of ``vlr.RECOVERABLE_EXCEPTIONS`` (that event was
            skipped).
        disallowed_events: Event URLs skipped by the robots gate.
        failed_matches: Match URLs whose fetch or parse failed with a
            member of ``vlr.RECOVERABLE_EXCEPTIONS`` (isolated; other
            matches still resolve).
        disallowed_matches: Match URLs skipped by the robots gate.
        tbd_fixtures: The scheduled TBD-team matches captured for the
            refresh gate, de-duplicated by ``match_id`` (first wins) and
            sorted by ``(scheduled_at, match_id)``. A TBD match is still
            counted in ``excluded`` under ``tbd_team``.
        mode: ``"full"`` or ``"incremental"`` (D13/D16).
        fetched_matches: Number of match pages fetched this run (P42).
        reused_matches: Number of stored match outcomes reused without
            a request (always 0 in full mode).
        skipped_listings: Number of empty event listings skipped in
            incremental mode (0 in full mode).
        state_updates: ``key -> row`` state rows written by the driver
            only on its success path (listing and match entries).
    """

    fixtures: list[UpcomingFixture] = field(default_factory=list)
    excluded: dict[str, list[str]] = field(default_factory=dict)
    failed_events: list[str] = field(default_factory=list)
    disallowed_events: list[str] = field(default_factory=list)
    failed_matches: list[str] = field(default_factory=list)
    disallowed_matches: list[str] = field(default_factory=list)
    tbd_fixtures: list[TbdFixture] = field(default_factory=list)
    mode: str = "full"
    fetched_matches: int = 0
    reused_matches: int = 0
    skipped_listings: int = 0
    state_updates: dict[str, dict] = field(default_factory=dict)


def _naive_utc(value: datetime | None) -> datetime:
    """Normalise a clock value to a naive UTC datetime.

    Args:
        value: An aware or naive datetime, or ``None`` to use the
            current UTC clock.

    Returns:
        A naive UTC datetime with microseconds truncated.

    Raises:
        Nothing for a valid datetime or ``None``.
    """
    if value is None:
        return datetime.now(timezone.utc).replace(  # noqa: UP017
            tzinfo=None, microsecond=0
        )
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(  # noqa: UP017
            tzinfo=None, microsecond=0
        )
    return value.replace(microsecond=0)


def _parse_state_time(value: object) -> datetime | None:
    """Parse a stored naive-UTC state timestamp, returning ``None`` if bad.

    Args:
        value: The stored ``fetched_at`` or ``scheduled_at`` field.

    Returns:
        A naive UTC datetime, or ``None`` when the value is missing,
        non-string or unparseable.

    Raises:
        Nothing; invalid input yields ``None`` so the caller re-fetches.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    if candidate.endswith(("Z", "z")):
        candidate = candidate[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(  # noqa: UP017
            tzinfo=None
        )
    return parsed


def _format_state_time(value: datetime) -> str:
    """Format a naive UTC datetime for the state table.

    Args:
        value: A naive UTC datetime.

    Returns:
        The ISO-8601 string with second precision.
    """
    return value.isoformat(timespec="seconds")


def _decode_stored_outcome(data):
    """Decode a stored match outcome into a kind/value pair.

    Args:
        data: The stored JSON value: a fixture record dict, a
            :class:`TbdFixture` record dict, or an exclusion-reason
            string.

    Returns:
        ``("fixture", UpcomingFixture)``, ``("tbd", TbdFixture)``,
        ``("excluded", reason_str)``, or ``None`` when the data is
        malformed (so the caller re-fetches).

    Raises:
        Nothing; every malformed value yields ``None``.
    """
    if isinstance(data, str):
        return ("excluded", data) if data else None
    if not isinstance(data, dict):
        return None
    if "best_of" in data or "team_a_id" in data:
        try:
            return ("fixture", UpcomingFixture.from_record(data))
        except (KeyError, TypeError):
            return None
    if {"event", "match_id", "scheduled_at"} <= set(data):
        try:
            return ("tbd", TbdFixture.from_record(data))
        except (KeyError, TypeError):
            return None
    return None


def _stored_listing_item_count(stored: dict | None) -> int | None:
    """Return a stored listing row's ``item_count`` when well-formed.

    Args:
        stored: The stored ``listing:<url>`` state row, or ``None``.

    Returns:
        The stored integer ``item_count`` (``bool`` rejected), or
        ``None`` when the row, its ``data`` or the count is missing or
        malformed.

    Raises:
        Nothing.
    """
    if not isinstance(stored, dict):
        return None
    data = stored.get("data")
    if not isinstance(data, dict):
        return None
    count = data.get("item_count")
    if not isinstance(count, int) or isinstance(count, bool):
        return None
    return count


def _should_skip_empty_listing(
    stored: dict | None, now: datetime
) -> bool:
    """Return whether an empty listing can be reused without a fetch.

    A listing is only skipped after two consecutive fetches returned
    zero items: the stored row must record ``item_count == 0`` and
    ``prev_item_count == 0`` (a >0 to 0 transition, or a first-ever
    empty fetch, is re-fetched once to rule out a transient empty
    page), and it was fetched under
    :data:`INCREMENTAL_EMPTY_LISTING_HOURS` ago.

    Args:
        stored: The stored ``listing:<url>`` state row, or ``None``.
        now: The current naive UTC time.

    Returns:
        ``True`` only when the stored row records two consecutive zero
        counts and was fetched under
        :data:`INCREMENTAL_EMPTY_LISTING_HOURS` ago (a malformed row or
        missing timestamp returns ``False``).

    Raises:
        Nothing.
    """
    if not isinstance(stored, dict):
        return False
    data = stored.get("data")
    if not isinstance(data, dict):
        return False
    item_count = data.get("item_count")
    prev_item_count = data.get("prev_item_count")
    if (
        not isinstance(item_count, int)
        or isinstance(item_count, bool)
        or item_count != 0
        or not isinstance(prev_item_count, int)
        or isinstance(prev_item_count, bool)
        or prev_item_count != 0
    ):
        return False
    fetched_at = _parse_state_time(stored.get("fetched_at"))
    if fetched_at is None:
        return False
    age = now - fetched_at
    return age < timedelta(hours=INCREMENTAL_EMPTY_LISTING_HOURS)


def _needs_match_fetch(
    item: vlr.ListingItem, stored: dict | None, now: datetime
) -> bool:
    """Apply D16's match re-fetch conditions.

    A match page is fetched when there is no stored state, either
    fingerprint is missing or changed, the stored outcome is malformed,
    the stored ``fetched_at`` is at least
    :data:`INCREMENTAL_MAX_AGE_HOURS` old, or the stored outcome is a
    TBD record whose ``scheduled_at`` is within the next
    :data:`INCREMENTAL_HOT_HOURS` or already past.

    Args:
        item: The current listing card.
        stored: The stored ``match:<id>`` row, or ``None``.
        now: The current naive UTC time.

    Returns:
        ``True`` when the page must be fetched, ``False`` to reuse.

    Raises:
        Nothing.
    """
    if not isinstance(stored, dict):
        return True
    stored_fp = stored.get("fingerprint")
    if (
        stored_fp is None
        or item.fingerprint is None
        or stored_fp != item.fingerprint
    ):
        return True
    fetched_at = _parse_state_time(stored.get("fetched_at"))
    if fetched_at is None:
        return True
    if now - fetched_at >= timedelta(
        hours=INCREMENTAL_MAX_AGE_HOURS
    ):
        return True
    decoded = _decode_stored_outcome(stored.get("data"))
    if decoded is None:
        return True
    kind, value = decoded
    if kind == "tbd":
        scheduled = _parse_state_time(value.scheduled_at)
        if scheduled is None:
            return True
        if scheduled <= now + timedelta(hours=INCREMENTAL_HOT_HOURS):
            return True
    return False


def get_upcoming_fixtures(
    event_urls,
    robots_parser: RobotFileParser,
    *,
    sleep: Callable[[float], None] = time.sleep,
    state: dict[str, dict] | None = None,
    mode: str = "full",
    now: datetime | None = None,
) -> UpcomingRun:
    """Resolve upcoming fixtures, optionally in incremental mode (D16).

    For each event URL in order: gate it with
    :func:`scraper.vlr.assert_allowed` (a disallowed event is recorded
    and skipped); fetch the listing via
    ``vlr.fetch_page(..., use_cache=False)`` (an event-level
    ``RECOVERABLE_EXCEPTIONS`` failure is recorded and that event
    skipped); extract listing items via
    :func:`scraper.vlr.parse_event_listing_items` and join relative links
    against ``vlr.BASE_URL``. A match URL already seen in an earlier
    event is skipped before the robots gate (first occurrence wins). In
    ``incremental`` mode a listing stored empty for two consecutive
    fetches under :data:`INCREMENTAL_EMPTY_LISTING_HOURS` is skipped
    without a fetch (a transition from nonempty to empty is re-fetched
    once before the skip starts),
    and each listing card reuses its stored ``match:<id>`` outcome when
    all D16 conditions say fresh (no robots check or delay for a reuse);
    otherwise it is robots-gated, fetched uncached, parsed and converted
    via :func:`match_to_fixture`. Every fetched listing and match writes
    a ``state_updates`` row. Per-match ``RECOVERABLE_EXCEPTIONS`` are
    isolated; excluded matches are logged at INFO and tallied by reason.
    A match excluded as ``tbd_team`` with a schedule is also recorded as
    a :class:`TbdFixture` (still tallied under ``excluded``). Fixtures
    and TBD fixtures are de-duplicated by ``match_id`` (first wins) and
    sorted by ``(scheduled_at, match_id)``.

    Args:
        event_urls: The configured upcoming event listing URLs. May be
            empty, which yields an empty run (off-season).
        robots_parser: An already-parsed :class:`RobotFileParser` to
            gate every real event and match URL fetch.
        sleep: Callable invoked as ``sleep(vlr.POLITE_DELAY_SECONDS)``
            before every real fetch but the first (keyword-only; reused
            outcomes make no request and do not sleep).
        state: Optional stored state mapping ``key -> row`` from
            :func:`scraper.cache.get_upcoming_state`. Ignored in full
            mode except that callers may still pass it.
        mode: ``"full"`` (today's behaviour) or ``"incremental"``
            (D13/D16; only cadence runs).
        now: Optional injected clock for tests; ``None`` uses the
            current UTC time. Normalised to naive UTC internally.

    Returns:
        An :class:`UpcomingRun` with the resolved fixtures, captured TBD
        fixtures, excluded tally, failed/disallowed URL lists, mode,
        fetch/reuse/skip counters and state updates.

    Raises:
        ValueError: If ``mode`` is not ``"full"`` or ``"incremental"``.
        Nothing for expected network/parse failures, which are recorded
            in the returned run; a programming error still propagates.
    """
    if mode not in ("full", "incremental"):
        raise ValueError(f"unknown mode {mode!r}")
    stored_state = state if isinstance(state, dict) else {}
    now_naive = _naive_utc(now)
    fixtures_by_id: dict[str, UpcomingFixture] = {}
    tbd_by_id: dict[str, TbdFixture] = {}
    excluded: dict[str, list[str]] = {}
    failed_events: list[str] = []
    disallowed_events: list[str] = []
    failed_matches: list[str] = []
    disallowed_matches: list[str] = []
    state_updates: dict[str, dict] = {}
    fetched_matches = 0
    reused_matches = 0
    skipped_listings = 0
    seen_urls: set[str] = set()
    fetched = False

    for event_url in event_urls:
        listing_key = "listing:" + event_url
        stored_listing = stored_state.get(listing_key)
        if mode == "incremental" and _should_skip_empty_listing(
            stored_listing, now_naive
        ):
            skipped_listings += 1
            continue
        try:
            vlr.assert_allowed(event_url, robots_parser)
        except vlr.VlrRobotsError as exc:
            logger.warning(
                "robots.txt disallows event %s: %s; skipping", event_url, exc
            )
            disallowed_events.append(event_url)
            continue

        if fetched:
            sleep(vlr.POLITE_DELAY_SECONDS)
        fetched = True
        try:
            html = vlr.fetch_page(event_url, use_cache=False)
            items = vlr.parse_event_listing_items(html)
        except vlr.RECOVERABLE_EXCEPTIONS as exc:
            logger.error("event %s failed: %s; skipping", event_url, exc)
            failed_events.append(event_url)
            continue
        previous_item_count = _stored_listing_item_count(
            stored_listing
        )
        state_updates[listing_key] = {
            "fingerprint": None,
            "data": {
                "item_count": len(items),
                "prev_item_count": previous_item_count,
            },
            "fetched_at": _format_state_time(now_naive),
        }

        for item in items:
            url = (
                item.url
                if item.url.startswith("http")
                else vlr.BASE_URL + item.url
            )
            if url in seen_urls:
                continue
            seen_urls.add(url)
            stored_match = (
                stored_state.get("match:" + item.match_id)
                if mode == "incremental" and item.match_id
                else None
            )
            reuse = False
            outcome = None
            if (
                mode == "incremental"
                and item.match_id
                and not _needs_match_fetch(item, stored_match, now_naive)
            ):
                outcome = _decode_stored_outcome(stored_match.get("data"))
                reuse = outcome is not None
            if reuse:
                kind, value = outcome
                reused_matches += 1
                if kind == "excluded":
                    logger.info(
                        "match %s excluded: %s", item.match_id, value
                    )
                    excluded.setdefault(value, []).append(item.match_id)
                elif kind == "fixture":
                    if value.match_id not in fixtures_by_id:
                        fixtures_by_id[value.match_id] = value
                else:
                    logger.info(
                        "match %s excluded: %s",
                        value.match_id,
                        ExclusionReason.TBD_TEAM,
                    )
                    excluded.setdefault(
                        ExclusionReason.TBD_TEAM, []
                    ).append(value.match_id)
                    if value.match_id not in tbd_by_id:
                        tbd_by_id[value.match_id] = value
                continue

            try:
                vlr.assert_allowed(url, robots_parser)
            except vlr.VlrRobotsError as exc:
                logger.warning(
                    "robots.txt disallows match %s: %s; skipping", url, exc
                )
                disallowed_matches.append(url)
                continue

            if fetched:
                sleep(vlr.POLITE_DELAY_SECONDS)
            fetched = True
            try:
                match_html = vlr.fetch_page(url, use_cache=False)
                match = vlr.parse_match(match_html, url)
            except vlr.RECOVERABLE_EXCEPTIONS as exc:
                logger.warning("match %s failed: %s; skipping", url, exc)
                failed_matches.append(url)
                continue

            result = match_to_fixture(match)
            if isinstance(result, str):
                logger.info(
                    "match %s excluded: %s", match.match_id, result
                )
                excluded.setdefault(result, []).append(match.match_id)
                state_data = result
                if (
                    result == ExclusionReason.TBD_TEAM
                    and match.date is not None
                ):
                    tbd = TbdFixture(
                        match_id=match.match_id,
                        event=match.event_name,
                        scheduled_at=match.date.isoformat(
                            timespec="seconds"
                        ),
                    )
                    if tbd.match_id not in tbd_by_id:
                        tbd_by_id[tbd.match_id] = tbd
                    state_data = tbd.to_record()
            else:
                if result.match_id not in fixtures_by_id:
                    fixtures_by_id[result.match_id] = result
                state_data = result.to_record()
            fetched_matches += 1
            state_updates["match:" + match.match_id] = {
                "fingerprint": item.fingerprint,
                "data": state_data,
                "fetched_at": _format_state_time(now_naive),
            }

    fixtures = sorted(
        fixtures_by_id.values(),
        key=lambda fixture: (fixture.scheduled_at, fixture.match_id),
    )
    tbd_fixtures = sorted(
        tbd_by_id.values(),
        key=lambda fixture: (fixture.scheduled_at, fixture.match_id),
    )
    return UpcomingRun(
        fixtures=fixtures,
        excluded=excluded,
        failed_events=failed_events,
        disallowed_events=disallowed_events,
        failed_matches=failed_matches,
        disallowed_matches=disallowed_matches,
        tbd_fixtures=tbd_fixtures,
        mode=mode,
        fetched_matches=fetched_matches,
        reused_matches=reused_matches,
        skipped_listings=skipped_listings,
        state_updates=state_updates,
    )
