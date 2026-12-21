"""Command-line scrape driver (roadmap M7).

The end-to-end entry point tying ``config`` and ``scraper.vlr``
together: walks every event URL in ``config.ACTIVE.event_urls``,
checks each against vlr.gg's robots.txt (the same parsed file also
gates every individual match page it fetches), and fetches/parses
every match through :func:`scraper.vlr.get_matches_from_event`,
writing each through the SQLite page/match cache as it goes. Rate
limiting (``POLITE_DELAY_SECONDS`` between uncached fetches) and disk
caching already live inside ``scraper.vlr``/``scraper.cache``; this
module adds the robots.txt gate and the per-event error isolation.

Re-running the driver is idempotent at the fetch layer: cached
pages/matches are served from disk, so the second run makes no HTTP
requests for already-cached data.

Exit codes:

- ``0`` — every configured event URL was processed successfully.
- ``1`` — at least one event — or individual match page — failed with
  a fetch or parse error (a retryable condition), but the robots.txt
  fetch itself succeeded.
- ``2`` — the robots.txt fetch failed, so the run aborted before any
  event was touched: scraping without knowing the rules is a hard
  stop (description.txt's scraping-etiquette row lists robots.txt as a
  requirement, not a suggestion); or a ``--tracked-events`` run found
  an invalid event registry/policy, in which case nothing was fetched.
- ``3`` — no event failed, but at least one event (or individual
  match page) was disallowed by robots.txt: a policy stop for those
  URLs, deliberately distinct from ``1`` so automation retrying on
  ``1`` never retries a policy-disallowed URL.
- ``4`` — configuration error: ``--scope`` names an unknown scope or
  ``--event-id`` names an id outside the scope (M47.1a). Nothing has
  been scraped for that invocation.
- ``5`` — vlr.gg blocked or rate-limited the scrape: HTTP 403 or 429 on
  robots.txt or any page, or repeated HTTP 5xx responses. The run
  stopped immediately, made no further requests, and logged the
  summary of what was already scraped. **Do not retry** and do not
  work around it; notify and investigate on vlr.gg before any manual
  re-run (M47.1a addendum).
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections.abc import Sequence

from drivers import event_registry as er
from scraper import vlr
from utils import config

logger = logging.getLogger(__name__)

# The failures that mean "this one event went wrong", not "the whole
# run is broken": a bad event is logged and skipped so the remaining
# configured events still get scraped. Anything not listed here (a
# programming error) propagates instead of being silently swallowed.
# The tuple itself is defined once in scraper.vlr
# (RECOVERABLE_EXCEPTIONS), which uses the same set for its per-match
# isolation in get_matches_from_event; this module only aliases it, so
# the two error-isolation layers cannot silently diverge.
_RECOVERABLE_EXCEPTIONS = vlr.RECOVERABLE_EXCEPTIONS

# Sleep seam for tests: the scope loop calls ``_sleep(args.delay)``
# between consecutive events without sleeping in unit tests.
_sleep = time.sleep


def _dedupe_preserving_order(urls: Sequence[str]) -> tuple[str, ...]:
    """Deduplicate a URL sequence, preserving first-occurrence order.

    ``--include-history`` concatenates ``event_urls`` and
    ``history_event_urls``; if a URL appears in both (a future edit)
    it must be scraped once, not twice, while keeping the configured
    order of the combined list.

    Args:
        urls: The URL sequence to deduplicate.

    Returns:
        A tuple of the unique URLs in their first-occurrence order.

    Raises:
        Nothing.
    """
    seen: set[str] = set()
    out: list[str] = []
    for url in urls:
        if url in seen:
            continue
        seen.add(url)
        out.append(url)
    return tuple(out)


def _parse_delay(value: str) -> float:
    """Parse and validate one ``--delay`` argument value.

    Args:
        value: The raw command-line string for ``--delay``.

    Returns:
        The delay in seconds as a finite ``float`` of at least 1.0.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a finite
            number, or is less than 1.0 second.
    """
    try:
        delay = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"invalid delay {value!r}: expected a number >= 1.0"
        ) from exc
    if not math.isfinite(delay):
        raise argparse.ArgumentTypeError(
            f"invalid delay {value!r}: expected a finite number >= 1.0"
        )
    if delay < 1.0:
        raise argparse.ArgumentTypeError(
            f"delay must be >= 1.0 second, got {delay:g}"
        )
    return delay


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the scrape.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]`` (argparse's standard behavior). Passed
            through explicitly so tests can exercise the flag without
            touching the process-wide ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with attributes ``no_cache``
        (``bool``): ``True`` when ``--no-cache`` was passed, ``False``
        otherwise; ``include_history`` (``bool``): ``True`` when
        ``--include-history`` was passed, ``False`` otherwise;
        ``scope`` (``Optional[str]``): the ``--scope`` name or
        ``None``; ``event_ids`` (``list[int]``): the repeatable
        ``--event-id`` ids (empty when omitted); ``delay``
        (``float``): the polite delay in seconds between uncached
        match fetches (default ``POLITE_DELAY_SECONDS``, minimum 1.0);
        and ``cached_completed_listings`` (``Optional[str]``): the
        path passed to ``--cached-completed-listings``, a
        pre-discovery registry snapshot used to restrict cached-listing
        reuse to events already completed before this run (P42 D17),
        or ``None`` when the flag was not passed.

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior,
            e.g. an unknown flag, ``--event-id`` without ``--scope``,
            ``--scope`` combined with ``--include-history``, or a
            ``--delay`` below 1.0 second).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Scrape every configured vlr.gg event through the local cache, "
            "respecting robots.txt and a polite delay between uncached fetches."
        )
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help=(
            "bypass the SQLite page/match cache: always fetch fresh over "
            "HTTP (the polite delay then applies between every match fetch)"
        ),
    )
    parser.add_argument(
        "--include-history",
        action="store_true",
        help=(
            "additionally scrape config.history_event_urls (the opt-in "
            "2024/25 Stage events) alongside event_urls; off by default "
            "so the weekly refresh and CI cache are unchanged"
        ),
    )
    parser.add_argument(
        "--scope",
        default=None,
        help=(
            "scrape one isolated config.event_scopes entry using its own "
            "cache DB and event allowlist (M47.1a); mutually exclusive "
            "with --include-history"
        ),
    )
    parser.add_argument(
        "--event-id",
        dest="event_ids",
        action="append",
        type=int,
        default=[],
        help=(
            "restrict a --scope scrape to this event id (repeatable); "
            "requires --scope and must be an id in that scope"
        ),
    )
    parser.add_argument(
        "--delay",
        type=_parse_delay,
        default=vlr.POLITE_DELAY_SECONDS,
        help=(
            "polite delay in seconds between uncached match fetches "
            f"(default {vlr.POLITE_DELAY_SECONDS}; minimum 1.0)"
        ),
    )
    parser.add_argument(
        "--cached-completed-listings",
        default=None,
        metavar="PATH",
        help=(
            "pre-discovery registry snapshot: for registry scope members "
            "whose status is completed in both this snapshot and the "
            "current registry, use the cached listing instead of "
            "refreshing it; a missing or invalid snapshot refreshes all "
            "(P42 D17)"
        ),
    )
    parser.add_argument(
        "--tracked-events",
        default=None,
        help=(
            "scrape the completed-match URLs of the tracked-events "
            "registry at this path, selected for --tracked-version"
        ),
    )
    parser.add_argument(
        "--tracked-version",
        default=None,
        help=(
            "dataset version whose region selection is used with "
            "--tracked-events (required together with it)"
        ),
    )
    parser.add_argument(
        "--event-policy",
        default=str(er.DEFAULT_POLICY_PATH),
        help=(
            "event discovery policy JSON used with --tracked-events "
            f"(default: {er.DEFAULT_POLICY_PATH})"
        ),
    )
    args = parser.parse_args(argv)
    if args.event_ids and args.scope is None:
        parser.error("--event-id requires --scope")
    if args.scope is not None and args.include_history:
        parser.error("--scope and --include-history are mutually exclusive")
    if args.tracked_version is not None and args.scope is not None:
        parser.error(
            "--tracked-version and --scope are mutually exclusive"
        )
    if args.scope is None and (
        (args.tracked_events is None) != (args.tracked_version is None)
    ):
        parser.error(
            "--tracked-events and --tracked-version must be used "
            "together"
        )
    if args.tracked_events is not None and args.include_history:
        parser.error(
            "--tracked-events and --include-history are mutually "
            "exclusive"
        )
    return args


def _build_summary(
    ok_count: int,
    total_events: int,
    failed_urls: Sequence[str],
    disallowed_urls: Sequence[str],
    total_matches: int,
    robots_skipped_matches: Sequence[str] = (),
    failed_matches: Sequence[str] = (),
) -> str:
    """Build the one-line run summary shared by every exit path of main.

    The summary branches in :func:`main` (all events ok; at least one
    failed event; no failures but some robots-disallowed events; some
    individual match pages robots-disallowed) all funnel through this
    single builder so the wording and count formatting live in exactly
    one place — a future change to the summary (e.g. adding a counted
    category) cannot silently drift between independently-formatted
    branches.

    Args:
        ok_count: Number of events processed successfully (derived by
            the caller as the complement of ``failed_urls`` and
            ``disallowed_urls`` over ``total_events``).
        total_events: Number of configured event URLs for the run.
        failed_urls: URLs of events that failed with a fetch/parse
            error. Rendered as a parenthesized list when non-empty; when
            empty but ``disallowed_urls`` is non-empty, rendered as
            ``0 failed`` so the summary stays explicit about both
            counters; omitted entirely when both lists are empty.
        disallowed_urls: URLs of events skipped because robots.txt
            disallows them. Rendered as a parenthesized list when
            non-empty; when empty but ``failed_urls`` is non-empty,
            rendered as ``0 disallowed by robots`` so the summary never
            looks like a robots stop was silently swallowed by the
            failure list; omitted entirely when both lists are empty.
        total_matches: Total number of matches scraped across all
            succeeded events.
        robots_skipped_matches: URLs of individual match pages that
            passed the event-level robots gate but were then disallowed
            by the per-match gate inside
            :func:`scraper.vlr.get_matches_from_event`. Rendered as a
            count-only clause when non-empty (the per-URL warnings are
            already logged one per skip by that function, and a
            disallowed path prefix can easily skip dozens of URLs — a
            count keeps the summary readable). A non-empty list makes
            :func:`main` return ``3``, same as an event-level
            disallow: a run whose match pages are policy-blocked must
            not exit ``0``.
        failed_matches: URLs of individual match pages that failed to
            fetch or parse (logged and skipped by
            :func:`scraper.vlr.get_matches_from_event`). Rendered as a
            count-only clause when non-empty, mirroring
            ``robots_skipped_matches`` (the per-URL warnings are
            already logged one per skip by that function). A non-empty
            list makes :func:`main` return ``1``, same as an
            event-level failure: a run whose match pages all failed to
            fetch/parse must not exit ``0`` (the event page itself
            succeeded, but zero of its matches did).

    Returns:
        The formatted summary string, e.g. ``"2/3 events ok; 1 failed
        (http://...); 0 disallowed by robots; 98 total matches"``.

    Raises:
        Nothing; pure string formatting.
    """
    parts = [f"{ok_count}/{total_events} events ok"]
    if failed_urls:
        parts.append(f"{len(failed_urls)} failed ({', '.join(failed_urls)})")
    elif disallowed_urls:
        # No failures but robots stops happened: say "0 failed"
        # explicitly so the summary never looks like the failed count
        # was simply forgotten.
        parts.append("0 failed")
    if disallowed_urls:
        parts.append(
            f"{len(disallowed_urls)} disallowed by robots"
            f" ({', '.join(disallowed_urls)})"
        )
    elif failed_urls:
        # No robots stops but genuine failures happened: say "0
        # disallowed by robots" explicitly so the summary never looks
        # like a robots stop was silently swallowed by the failure list.
        parts.append("0 disallowed by robots")
    if robots_skipped_matches:
        n = len(robots_skipped_matches)
        page_word = "page" if n == 1 else "pages"
        parts.append(f"{n} match {page_word} disallowed by robots")
    if failed_matches:
        n = len(failed_matches)
        page_word = "page" if n == 1 else "pages"
        parts.append(f"{n} match {page_word} failed to fetch/parse")
    parts.append(f"{total_matches} total matches")
    return "; ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the scrape driver end to end.

    Logging is configured first so ``scraper.vlr``'s existing warning
    calls (e.g. an unrecognized veto-note phrasing) are visible when
    run from the CLI. The robots.txt parser is then fetched once up
    front: if that fetch fails, the whole run aborts with exit code
    ``2`` before any event is touched; if vlr.gg blocks or rate-limits
    that fetch (403/429 or repeated 5xx), the run stops with exit code
    ``5`` and nothing is scraped. Each configured event URL is checked
    with :func:`scraper.vlr.assert_allowed`; a ``VlrRobotsError`` skips
    that one event only (robots says no — a hard stop for that URL,
    not a bug to route around) and is tracked separately from genuine
    failures. Events that pass are scraped via
    :func:`scraper.vlr.get_matches_from_event` (``use_cache`` forwarded
    from ``--no-cache``; the same robots parser is passed through so
    every individual match page is gated too, and the URLs it skips
    are collected via its ``robots_skipped`` list so per-match policy
    stops surface in the summary and exit code instead of being
    silently dropped; per-match fetch/parse failures are likewise
    collected via its ``failed_matches`` list so an event whose
    matches all fail is not miscounted as fully ok) inside a per-event
    ``try/except`` over
    ``_RECOVERABLE_EXCEPTIONS``, so one bad event is logged and skipped
    rather than taking down the remaining events — the same isolation
    principle ``parse_match`` applies to a single bad veto note. A
    ``VlrBlockedError`` (403/429 or repeated 5xx) is not recoverable:
    the loop stops immediately, no further event or match is
    requested, and the one-line summary of progress so far is logged
    before returning exit code ``5`` (do not retry). A one-line summary
    of ok/failed/disallowed counts, per-match robots skips and
    fetch/parse failures, and the total match count is logged at the
    end.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``. When ``--include-history``
            is passed, the configured ``history_event_urls`` are
            scraped in addition to ``event_urls`` (de-duplicated,
            order preserved); without it only ``event_urls`` are
            scraped. When ``--scope`` is passed, that scope's event
            URLs (optionally filtered by ``--event-id``) are scraped
            with ``db_path=scope.cache_db`` and ``delay_seconds`` set
            to ``--delay``, sleeping ``--delay`` between consecutive
            events; when the scope declares ``tracked_events_version``,
            the registry (``--tracked-events``, default the repo file)
            and policy are loaded first, members come from
            :func:`drivers.event_registry.scope_members`, and each
            event forwards its ``refresh_listing`` flag; with
            ``--cached-completed-listings PATH`` a registry member
            whose status is ``completed`` in both the pre-discovery
            snapshot at ``PATH`` and the current registry is forced to
            ``refresh_listing=False`` (an event that just flipped to
            completed refreshes its listing once; ongoing members keep
            refreshing, upcoming stay unscraped; a missing or invalid
            snapshot logs a WARNING and fails safe by refreshing all);
            an ``EventRegistryError`` logs and returns ``2`` before any
            HTTP. Default mode never reads ``event_scopes`` and
            forwards no ``db_path``. When ``--tracked-events`` is
            passed (with ``--tracked-version``), the registry and
            policy are loaded first; an ``EventRegistryError`` logs and
            returns ``2`` before any HTTP, and an empty selected URL
            list logs a WARNING and returns ``0``; otherwise the URL
            list is ``completed_scrape_urls`` of the version-selected
            events.

    Returns:
        ``0`` if every configured event succeeded (or ``--tracked-events``
        selected no URLs to scrape); ``1`` if at least
        one event — or individual match page — failed with a fetch or
        parse error (a retryable condition); ``2`` if the robots.txt
        fetch itself failed, in which case nothing was scraped, or if
        ``--tracked-events`` found an invalid registry/policy; ``3``
        if no event failed but at least one event — or individual match
        page — was disallowed by robots.txt (a policy stop, deliberately
        distinct from ``1`` so automation retrying on ``1`` never
        retries a policy-disallowed URL; the match-page case is a run
        whose event pages passed the gate but whose match pages are all
        policy-blocked, which must not report success with zero data);
        ``4`` if ``--scope`` names an unknown scope or ``--event-id``
        names an id outside the scope (a configuration error; nothing is
        scraped); ``5`` if vlr.gg blocked or rate-limited the run (HTTP
        403/429 on robots.txt or any page, or repeated 5xx): the run
        stopped immediately, logged what it had scraped, and must not
        be retried automatically.

    Raises:
        Nothing; all expected failure modes are converted to exit
            codes. Programming errors (e.g. a bug inside
            ``get_matches_from_event``) propagate as normal exceptions
            rather than being swallowed.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    tracked_urls: tuple[str, ...] | None = None
    if args.tracked_events is not None and args.scope is None:
        try:
            policy = er.load_policy(args.event_policy)
            registry = er.load_registry(args.tracked_events)
            selected = er.select_events(
                registry, policy, args.tracked_version
            )
        except er.EventRegistryError as exc:
            logger.error(
                "aborting: invalid event registry or policy (%s); "
                "nothing scraped",
                exc,
            )
            return 2
        tracked_urls = er.completed_scrape_urls(selected)
        if not tracked_urls:
            logger.warning(
                "no tracked events to scrape for version %s; "
                "nothing scraped",
                args.tracked_version,
            )
            return 0

    scope = None
    scope_members_list = None
    completed_ids: set[int] = set()
    baseline_completed_ids: set[int] = set()
    if args.scope is not None:
        scopes = config.ACTIVE.event_scopes
        scope = scopes.get(args.scope)
        if scope is None:
            logger.error(
                "unknown --scope %r; known scopes: %s",
                args.scope,
                ", ".join(sorted(scopes)) or "(none configured)",
            )
            return 4
        if (
            args.tracked_events is not None
            and scope.tracked_events_version is None
        ):
            logger.error(
                "--tracked-events requires a scope with "
                "tracked_events_version; scope %r has none",
                args.scope,
            )
            return 4
        if scope.tracked_events_version is not None:
            registry_path = (
                args.tracked_events
                if args.tracked_events is not None
                else er.DEFAULT_REGISTRY_PATH
            )
            try:
                policy = er.load_policy(args.event_policy)
                registry = er.load_registry(registry_path)
                completed_ids = {
                    event.id
                    for event in registry
                    if event.status == "completed"
                }
                if args.cached_completed_listings is not None:
                    try:
                        baseline = er.load_registry(
                            args.cached_completed_listings
                        )
                        baseline_completed_ids = {
                            event.id
                            for event in baseline
                            if event.status == "completed"
                        }
                    except er.EventRegistryError as exc:
                        logger.warning(
                            "ignoring --cached-completed-listings "
                            "snapshot %s (%s); refreshing all completed "
                            "listings",
                            args.cached_completed_listings,
                            exc,
                        )
                scope_members_list = er.scope_members(
                    scope, registry, policy
                )
            except er.EventRegistryError as exc:
                logger.error(
                    "aborting: invalid event registry or policy (%s); "
                    "nothing scraped",
                    exc,
                )
                return 2
            known_events = scope_members_list
        else:
            known_events = tuple(
                er.ScopeMember(
                    id=event.id,
                    name=event.name,
                    region=event.region,
                    completed_url=event.url,
                    required=True,
                    refresh_listing=False,
                    scrape=True,
                )
                for event in scope.events
            )
        if args.event_ids:
            known_ids = {member.id for member in known_events}
            unknown = [
                event_id
                for event_id in args.event_ids
                if event_id not in known_ids
            ]
            if unknown:
                logger.error(
                    "--event-id %s not in scope %r; scope ids: %s",
                    ", ".join(str(i) for i in unknown),
                    args.scope,
                    ", ".join(str(m.id) for m in known_events),
                )
                return 4

    # Robots.txt is fetched once for the whole run, then reused for
    # every event URL check (assert_allowed with rp passed in makes no
    # additional network calls — see the corresponding test in
    # tests/test_vlr.py). The consecutive-5xx counter is reset so each
    # run's block threshold starts from zero.
    vlr.reset_block_tracking()
    try:
        robots_parser = vlr.fetch_robots_parser()
    except vlr.VlrBlockedError as exc:
        logger.error(
            "stopping immediately: vlr.gg blocked or rate-limited the "
            "robots.txt fetch (%s); nothing scraped; do not retry",
            exc,
        )
        return 5
    except vlr.VlrFetchError as exc:
        logger.error(
            "aborting: could not fetch robots.txt (%s); "
            "not scraping without knowing the rules",
            exc,
        )
        return 2

    refresh_listing_by_url: dict[str, bool] = {}
    if tracked_urls is not None:
        event_urls = tracked_urls
    elif scope is not None:
        selected_members = [
            member for member in known_events if member.scrape
        ]
        if args.event_ids:
            wanted = set(args.event_ids)
            selected_members = [
                member
                for member in selected_members
                if member.id in wanted
            ]
        event_urls = tuple(
            member.completed_url for member in selected_members
        )
        if scope.tracked_events_version is not None:
            refresh_listing_by_url = {
                member.completed_url: (
                    False
                    if (
                        args.cached_completed_listings is not None
                        and member.id in completed_ids
                        and member.id in baseline_completed_ids
                    )
                    else member.refresh_listing
                )
                for member in selected_members
            }
    else:
        event_urls = config.ACTIVE.event_urls
        if args.include_history:
            event_urls = _dedupe_preserving_order(
                tuple(event_urls) + tuple(config.ACTIVE.history_event_urls)
            )
    use_cache = not args.no_cache
    scope_db = scope.cache_db if scope is not None else None
    default_delay = vlr.POLITE_DELAY_SECONDS
    extra_kwargs = {}
    if scope is not None:
        extra_kwargs["db_path"] = scope_db
        extra_kwargs["delay_seconds"] = args.delay
    elif args.delay != default_delay:
        extra_kwargs["delay_seconds"] = args.delay
    failed_urls: list[str] = []
    disallowed_urls: list[str] = []
    # Match URLs skipped by the per-match robots gate inside
    # get_matches_from_event. Collected here so a run whose event pages
    # pass the gate but whose match pages are disallowed (e.g. robots
    # allows the listing path but not the deeper match-page prefix)
    # surfaces the policy stop in the summary and exit code 3 rather
    # than exiting 0 with zero data.
    robots_skipped_matches: list[str] = []
    failed_matches: list[str] = []
    total_matches = 0
    attempted_events = 0
    blocked_url: str | None = None

    scope_mode = scope is not None
    for event_index, url in enumerate(event_urls):
        if scope_mode and event_index > 0:
            _sleep(args.delay)
        attempted_events += 1
        # Robots gate: a disallowed event is skipped entirely and
        # tracked separately from genuine failures — robots says no is
        # a policy stop for that URL, not a retryable bug, and the two
        # must not be conflated in the summary/exit code.
        try:
            vlr.assert_allowed(url, robots_parser)
        except vlr.VlrRobotsError as exc:
            logger.error(
                "robots.txt disallows %s: %s; skipping this event", url, exc
            )
            disallowed_urls.append(url)
            continue
        per_event_kwargs = dict(extra_kwargs)
        if url in refresh_listing_by_url:
            per_event_kwargs["refresh_listing"] = (
                refresh_listing_by_url[url]
            )
        try:
            matches = vlr.get_matches_from_event(
                url,
                use_cache=use_cache,
                robots_parser=robots_parser,
                robots_skipped=robots_skipped_matches,
                failed_matches=failed_matches,
                **per_event_kwargs,
            )
        except vlr.VlrBlockedError as exc:
            logger.error(
                "stopping immediately: vlr.gg blocked or rate-limited the "
                "scrape (%s); no further requests will be made; "
                "do not retry",
                exc,
            )
            blocked_url = url
            break
        except _RECOVERABLE_EXCEPTIONS as exc:
            logger.error("event %s failed: %s; skipping", url, exc)
            failed_urls.append(url)
            continue
        total_matches += len(matches)
        logger.info("event %s: %d matches", url, len(matches))

    # ok_count is derived from the attempted events minus the failure
    # lists rather than tracked by hand, so a future failure path that
    # forgets to append to a list cannot silently desync the printed
    # "ok" count. Events after a block are never attempted and so are
    # not counted as ok.
    ok_count = (
        attempted_events
        - len(failed_urls)
        - len(disallowed_urls)
        - (1 if blocked_url is not None else 0)
    )
    summary = _build_summary(
        ok_count,
        len(event_urls),
        failed_urls,
        disallowed_urls,
        total_matches,
        robots_skipped_matches,
        failed_matches,
    )
    if blocked_url is not None:
        logger.warning("summary: %s", summary)
        return 5
    if failed_urls or failed_matches:
        logger.warning("summary: %s", summary)
        return 1
    if disallowed_urls or robots_skipped_matches:
        logger.warning("summary: %s", summary)
        return 3
    logger.info("summary: %s", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
