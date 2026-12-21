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
    """

    fixtures: list[UpcomingFixture] = field(default_factory=list)
    excluded: dict[str, list[str]] = field(default_factory=dict)
    failed_events: list[str] = field(default_factory=list)
    disallowed_events: list[str] = field(default_factory=list)
    failed_matches: list[str] = field(default_factory=list)
    disallowed_matches: list[str] = field(default_factory=list)
    tbd_fixtures: list[TbdFixture] = field(default_factory=list)


def get_upcoming_fixtures(
    event_urls,
    robots_parser: RobotFileParser,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> UpcomingRun:
    """Resolve upcoming fixtures across the given event URLs (D2/D3/D7).

    For each event URL in order: gate it with
    :func:`scraper.vlr.assert_allowed` (a disallowed event is recorded
    and skipped); fetch the listing via
    ``vlr.fetch_page(..., use_cache=False)`` (an event-level
    ``RECOVERABLE_EXCEPTIONS`` failure is recorded and that event
    skipped); extract match links via
    :func:`scraper.vlr.parse_event_match_links` and join relative links
    against ``vlr.BASE_URL``. A match URL already seen in an earlier
    event is skipped before the robots gate (first occurrence wins), so
    a match listed in two events is fetched at most once. Each match
    URL is then robots-gated, fetched with ``use_cache=False``, parsed
    with :func:`scraper.vlr.parse_match`, and converted via
    :func:`match_to_fixture`. Per-match ``RECOVERABLE_EXCEPTIONS`` are
    isolated and recorded (other matches still resolve); excluded
    matches are logged at INFO and tallied by reason. A match excluded
    as ``tbd_team`` with a schedule is also recorded as a
    :class:`TbdFixture` (still tallied under ``excluded``). Fixtures and
    TBD fixtures are de-duplicated by ``match_id`` (first occurrence
    wins) and sorted by ``(scheduled_at, match_id)``. The injected
    ``sleep`` is called
    before every actual ``fetch_page`` except the first of the run
    (``vlr.POLITE_DELAY_SECONDS``); robots checks make no HTTP request
    and so never sleep.

    Args:
        event_urls: The configured upcoming event listing URLs (e.g.
            ``config.ACTIVE.fixture_event_urls``). May be empty, which
            yields an empty run (off-season).
        robots_parser: An already-parsed :class:`RobotFileParser`
            (normally the one the driver fetched once up front) to gate
            every event and match URL.
        sleep: Callable invoked as ``sleep(vlr.POLITE_DELAY_SECONDS)``
            before every fetch but the first (keyword-only; injected so
            tests can count sleeps without real delays). Defaults to
            ``time.sleep``.

    Returns:
        An :class:`UpcomingRun` with the resolved (deduped, sorted)
        fixtures and TBD fixtures, the excluded tally, and the
        failed/disallowed URL lists.

    Raises:
        Nothing — every expected failure mode is recorded in the
            returned run rather than raised, mirroring the per-event /
            per-match isolation layers in ``drivers.scrape`` and
            ``scraper.vlr.get_matches_from_event``. A programming error
            (e.g. a ``TypeError``) still propagates.
    """
    fixtures_by_id: dict[str, UpcomingFixture] = {}
    tbd_by_id: dict[str, TbdFixture] = {}
    excluded: dict[str, list[str]] = {}
    failed_events: list[str] = []
    disallowed_events: list[str] = []
    failed_matches: list[str] = []
    disallowed_matches: list[str] = []
    seen_urls: set[str] = set()
    fetched = False

    for event_url in event_urls:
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
            links = vlr.parse_event_match_links(html)
        except vlr.RECOVERABLE_EXCEPTIONS as exc:
            logger.error("event %s failed: %s; skipping", event_url, exc)
            failed_events.append(event_url)
            continue

        for link in links:
            url = link if link.startswith("http") else vlr.BASE_URL + link
            if url in seen_urls:
                continue
            seen_urls.add(url)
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
                if (
                    result == ExclusionReason.TBD_TEAM
                    and match.date is not None
                    and match.match_id not in tbd_by_id
                ):
                    tbd_by_id[match.match_id] = TbdFixture(
                        match_id=match.match_id,
                        event=match.event_name,
                        scheduled_at=match.date.isoformat(
                            timespec="seconds"
                        ),
                    )
                continue
            if result.match_id not in fixtures_by_id:
                fixtures_by_id[result.match_id] = result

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
    )
