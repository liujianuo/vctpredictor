"""Capped, resumable, polite scrape driver for the tier-2 scope (M55b1).

Walks every event of one ``config.event_scopes`` entry (default
``tier2``) in config order: loads the event's match listing (from the
page cache when present unless ``--refresh-listings``), follows the
listing pagination pages, then serves every listed match from the
parsed-match cache, the page cache, or one polite HTTP fetch. A hard
per-run ``--max-fetches`` ceiling counts every HTTP request (listings,
pagination pages and match pages; robots.txt is not counted), the
progress JSON is written after every event, every 25 HTTP fetches and
at exit, and a re-run resumes exactly where a capped run stopped
because cached matches are skipped.

Exit codes:

- ``0`` — complete with no failures and no disallowed URLs (also the
  exit code of a ``--listings-only`` or ``--offline`` run unless it was
  blocked, capped or misconfigured).
- ``1`` — complete with at least one failed match (recoverable fetch
  or parse error).
- ``2`` — the robots.txt fetch failed; nothing was fetched.
- ``3`` — complete with at least one robots-disallowed URL and no
  failures.
- ``4`` — configuration error (unknown scope, foreign ``--event-id``,
  unreadable config); nothing was scraped.
- ``5`` — vlr.gg blocked the run (HTTP 403/429 or repeated 5xx); the
  run stopped immediately with no further request. Never retry a
  block automatically.
- ``6`` — the per-run fetch budget ran out; re-run to resume.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scraper import cache, vlr
from scraper.models import IllegalScoreError
from utils import config as config_module

logger = logging.getLogger(__name__)

# Sleep seam for tests: the HTTP-fetch step calls ``_sleep(delay)``
# between consecutive requests without sleeping in unit tests.
_sleep = time.sleep

_RECOVERABLE_EXCEPTIONS = vlr.RECOVERABLE_EXCEPTIONS

_PROGRESS_SCHEMA_VERSION = 1
_PROGRESS_EVERY_FETCHES = 25

# Pagination href pattern for an event's matches listing (D3): page 1
# is the configured listing URL, page 2+ appears as a link on it.
_PAGINATION_RE = re.compile(
    r"^/event/matches/(?P<id>\d+)/[^?#]*\?(?:[^#]*&)?page=(?P<page>\d+)"
)


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC datetime.

    A module-level seam so tests can inject a fixed clock into the
    progress timestamps.

    Returns:
        The current :class:`datetime.datetime` with
        ``tzinfo=timezone.utc``.
    """
    return datetime.now(timezone.utc)  # noqa: UP017


def _now_iso() -> str:
    """Render ``_utcnow()`` as a naive-UTC ISO-8601 string.

    Returns:
        The current UTC time as ``YYYY-MM-DDTHH:MM:SS.ffffff`` with no
        timezone suffix.
    """
    return _utcnow().astimezone(timezone.utc).replace(  # noqa: UP017
        tzinfo=None
    ).isoformat()


def _parse_max_fetches(value: str) -> int:
    """Parse and validate one ``--max-fetches`` argument value.

    Args:
        value: The raw command-line string.

    Returns:
        The non-negative integer fetch budget.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not an integer or is
            negative.
    """
    try:
        budget = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --max-fetches {value!r}: expected an integer >= 0"
        ) from exc
    if budget < 0:
        raise argparse.ArgumentTypeError(
            f"--max-fetches must be >= 0, got {budget}"
        )
    return budget


def _parse_delay(value: str) -> float:
    """Parse and validate one ``--delay`` argument value.

    Args:
        value: The raw command-line string.

    Returns:
        The polite delay in seconds as a finite float of at least 1.0.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a finite number
            or is below 1.0 second.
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
    """Parse the scrape_tier2 command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with the flags described in the
        module docstring: ``scope`` (str, default ``"tier2"``),
        ``event_ids`` (list[int]), ``max_fetches`` (int, default 1000),
        ``delay`` (float, default 1.5), ``refresh_listings`` (bool),
        ``listings_only`` (bool), ``offline`` (bool), ``output_dir``
        (str, default ``"data"``) and ``progress`` (str or None).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behaviour).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Capped, resumable, polite scrape of one vlr.gg event "
            "scope (default: tier2)."
        )
    )
    parser.add_argument("--scope", default="tier2")
    parser.add_argument(
        "--event-id",
        dest="event_ids",
        action="append",
        type=int,
        default=[],
    )
    parser.add_argument(
        "--max-fetches", type=_parse_max_fetches, default=1000
    )
    parser.add_argument("--delay", type=_parse_delay, default=1.5)
    parser.add_argument("--refresh-listings", action="store_true")
    parser.add_argument("--listings-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--progress", default=None)
    return parser.parse_args(argv)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically via a sibling temp file and ``os.replace``.

    Args:
        path: The destination JSON path; its parent directory is
            created if missing.
        data: The JSON-serialisable object to write (encoded with
            ``ensure_ascii=False`` and indent 2).

    Returns:
        Nothing.

    Raises:
        OSError: If the directory or temp file cannot be written or
            replaced (propagated from ``os.replace`` / ``open``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _new_event_entry(event) -> dict[str, Any]:
    """Build the zeroed progress entry for one scope event.

    Args:
        event: A :class:`utils.config.ScopeEvent`.

    Returns:
        A dict with the event's ``id``, ``name`` and ``region`` plus
        zeroed counts and empty observed-name/id lists.

    Raises:
        Nothing.
    """
    return {
        "id": event.id,
        "name": event.name,
        "region": event.region,
        "listing_cached": False,
        "listing_pages": 0,
        "listed": 0,
        "cached": 0,
        "fetched": 0,
        "parsed_from_cache": 0,
        "pending": 0,
        "failed": 0,
        "disallowed": 0,
        "unparseable_cards": 0,
        "observed_event_names": [],
        "observed_event_ids": [],
    }


def _unreached_event_entry(event) -> dict[str, Any]:
    """Build the null-count progress entry for an unreached event.

    Args:
        event: A :class:`utils.config.ScopeEvent`.

    Returns:
        A dict whose ``id``, ``name`` and ``region`` are set and whose
        counts are all ``None`` (events after a cap or block are never
        processed).

    Raises:
        Nothing.
    """
    entry = _new_event_entry(event)
    for key in (
        "listing_cached",
        "listing_pages",
        "listed",
        "cached",
        "fetched",
        "parsed_from_cache",
        "pending",
        "failed",
        "disallowed",
        "unparseable_cards",
    ):
        entry[key] = None
    return entry


def _compute_totals(events: list[dict[str, Any]]) -> dict[str, int]:
    """Sum the per-event counts into the progress totals block.

    Args:
        events: The per-event progress entries (reached or null).

    Returns:
        A dict of totals keyed ``events``, ``listed``, ``cached``,
        ``fetched``, ``parsed_from_cache``, ``pending``, ``failed``,
        ``disallowed`` and ``unparseable_cards``. ``None`` entries
        count as zero.

    Raises:
        Nothing.
    """
    keys = (
        "listed",
        "cached",
        "fetched",
        "parsed_from_cache",
        "pending",
        "failed",
        "disallowed",
        "unparseable_cards",
    )
    totals = {"events": len(events)}
    for key in keys:
        totals[key] = sum(
            entry[key] for entry in events if entry[key] is not None
        )
    return totals


def _progress_snapshot(
    *,
    scope_name: str,
    state: str,
    started_at: str,
    http_fetches: int,
    max_fetches: int,
    delay: float,
    events: list[dict[str, Any]],
    failed_urls: list[str],
    disallowed_urls: list[str],
) -> dict[str, Any]:
    """Build the progress JSON object for one write.

    Args:
        scope_name: The configured scope name.
        state: One of ``running``, ``complete``, ``capped``, ``blocked``,
            ``listings_only`` or ``offline``.
        started_at: Naive-UTC ISO timestamp of the run start.
        http_fetches: HTTP requests made so far in this run.
        max_fetches: The per-run HTTP fetch budget.
        delay: The polite delay in seconds.
        events: The per-event progress entries.
        failed_urls: URLs of matches that failed to fetch or parse.
        disallowed_urls: URLs robots.txt disallowed.

    Returns:
        The progress dict specified by M55b1 D3.

    Raises:
        Nothing.
    """
    return {
        "schema_version": _PROGRESS_SCHEMA_VERSION,
        "scope": scope_name,
        "state": state,
        "started_at": started_at,
        "updated_at": _now_iso(),
        "http_fetches": http_fetches,
        "max_fetches": max_fetches,
        "delay": delay,
        "totals": _compute_totals(events),
        "events": events,
        "failed_urls": list(failed_urls),
        "disallowed_urls": list(disallowed_urls),
    }


def _collect_pagination_hrefs(html: str, event_id: int) -> list[str]:
    """Collect the distinct pagination hrefs from a listing page.

    Args:
        html: The base listing page HTML.
        event_id: The scope event id; only hrefs for this event match.

    Returns:
        A list of pagination hrefs for distinct page numbers > 1, in
        ascending page-number order. The hrefs start with
        ``/event/matches/<id>/`` and are relative to ``vlr.BASE_URL``.

    Raises:
        Nothing.
    """
    by_page: dict[int, str] = {}
    for href in re.findall(r'href="([^"]+)"', html):
        match = _PAGINATION_RE.match(href)
        if match is None or int(match.group("id")) != event_id:
            continue
        page = int(match.group("page"))
        if page <= 1 or page in by_page:
            continue
        by_page[page] = href
    return [by_page[page] for page in sorted(by_page)]


def _collect_listing_items(
    listing_pages: list[str],
) -> tuple[list[vlr.ListingItem], int]:
    """Parse and de-duplicate the match items of every listing page.

    Args:
        listing_pages: The HTML of each listing page, base first then
            pagination pages in ascending order.

    Returns:
        A tuple ``(items, unparseable_cards)``: unique non-empty
        :class:`vlr.ListingItem` objects in first-seen order, and the
        number of cards whose match id could not be parsed (skipped).

    Raises:
        Nothing.
    """
    items: list[vlr.ListingItem] = []
    seen: set[str] = set()
    unparseable = 0
    for html in listing_pages:
        for item in vlr.parse_event_listing_items(html):
            if not item.match_id:
                unparseable += 1
                continue
            if item.match_id in seen:
                continue
            seen.add(item.match_id)
            items.append(item)
    return items, unparseable


def _record_observed(entry: dict[str, Any], match) -> None:
    """Record a match's event name and id in the event's observed sets.

    Args:
        entry: The per-event progress entry to update in place.
        match: A parsed :class:`scraper.models.Match`.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    name = match.event_name
    if name is not None and name not in entry["observed_event_names"]:
        entry["observed_event_names"].append(name)
        entry["observed_event_names"].sort()
    event_id = match.event_id
    if event_id is not None and event_id not in entry["observed_event_ids"]:
        entry["observed_event_ids"].append(event_id)
        entry["observed_event_ids"].sort()


def main(
    argv: Sequence[str] | None = None, config=None
) -> int:
    """Run the capped, resumable tier-2 scrape end to end.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.
        config: An optional already-loaded
            :class:`utils.config.Config` (a test seam; ``None`` loads
            the real ``config.json``).

    Returns:
        The process exit code documented in the module docstring.

    Raises:
        OSError / ValueError: If the progress file cannot be written
            (propagated from :func:`_atomic_write_json`).
        sqlite3.OperationalError: If the scope's cache database cannot
            be opened (propagated from ``scraper.cache``).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if config is None:
        try:
            config = config_module.load_config()
        except config_module.ConfigError as exc:
            logger.error("aborting: invalid config (%s)", exc)
            return 4
    scope = config.event_scopes.get(args.scope)
    if scope is None:
        logger.error("aborting: unknown scope %r", args.scope)
        return 4
    known_ids = {event.id for event in scope.events}
    for event_id in args.event_ids:
        if event_id not in known_ids:
            logger.error(
                "aborting: --event-id %d is not in scope %r",
                event_id,
                args.scope,
            )
            return 4
    wanted_ids = set(args.event_ids)
    selected_events = [
        event
        for event in scope.events
        if not wanted_ids or event.id in wanted_ids
    ]

    progress_path = Path(
        args.progress
        if args.progress is not None
        else Path(args.output_dir) / args.scope / "scrape_progress.json"
    )
    db_path = scope.cache_db

    vlr.reset_block_tracking()
    robots_parser = None
    if not args.offline:
        try:
            robots_parser = vlr.fetch_robots_parser()
        except vlr.VlrBlockedError as exc:
            logger.error(
                "stopping immediately: vlr.gg blocked the robots fetch "
                "(%s); no further requests will be made",
                exc,
            )
            return 5
        except (vlr.VlrRobotsError, vlr.VlrFetchError) as exc:
            logger.error(
                "aborting: could not fetch robots.txt (%s); not scraping "
                "without knowing the rules",
                exc,
            )
            return 2

    started_at = _now_iso()
    http_fetches = 0
    state = "running"
    entries: list[dict[str, Any]] = [
        _unreached_event_entry(event) for event in selected_events
    ]
    failed_urls: list[str] = []
    disallowed_urls: list[str] = []

    def write_progress(current_state: str) -> None:
        """Write the current progress snapshot atomically.

        Args:
            current_state: The state string to record.

        Returns:
            Nothing.

        Raises:
            OSError: If the progress file cannot be written.
        """
        snapshot = _progress_snapshot(
            scope_name=scope.name,
            state=current_state,
            started_at=started_at,
            http_fetches=http_fetches,
            max_fetches=args.max_fetches,
            delay=args.delay,
            events=entries,
            failed_urls=failed_urls,
            disallowed_urls=disallowed_urls,
        )
        _atomic_write_json(progress_path, snapshot)

    def run_http(fetch, url: str) -> tuple[str, Any]:
        """Run one HTTP fetch if the budget and robots rules allow it.

        Args:
            fetch: Zero-argument callable performing the HTTP fetch
                and returning its result.
            url: The URL being fetched (robots gate and error record).

        Returns:
            A tuple ``(outcome, result)`` where ``outcome`` is ``"ok"``
            (``result`` is the fetch's return value), ``"failed"`` (a
            recoverable fetch/parse error; ``result`` is ``None``),
            ``"disallowed"`` (robots.txt says no), ``"capped"`` (the
            per-run HTTP budget is exhausted) or ``"blocked"``
            (``VlrBlockedError``; the caller must stop at once).

        Raises:
            Nothing: ``VlrBlockedError`` and the recoverable errors are
            converted into outcomes.
        """
        nonlocal http_fetches
        if http_fetches >= args.max_fetches:
            return "capped", None
        assert robots_parser is not None
        try:
            vlr.assert_allowed(url, robots_parser)
        except vlr.VlrRobotsError:
            return "disallowed", None
        if http_fetches > 0:
            _sleep(args.delay)
        http_fetches += 1
        try:
            result = fetch()
        except vlr.VlrBlockedError:
            return "blocked", None
        except _RECOVERABLE_EXCEPTIONS:
            return "failed", None
        if http_fetches % _PROGRESS_EVERY_FETCHES == 0:
            write_progress("running")
        return "ok", result

    halted: str | None = None
    for index, event in enumerate(selected_events):
        entry = _new_event_entry(event)
        entries[index] = entry
        listing_pages_html: list[str] = []

        # Step 1: the base listing page (cached unless refreshed).
        base_url = event.url
        cached_html = None
        if not args.refresh_listings:
            cached_html = cache.get_cached_page(base_url, db_path=db_path)
        if cached_html is not None:
            entry["listing_cached"] = True
            listing_pages_html.append(cached_html)
        elif args.offline:
            logger.warning(
                "event %s: listing not cached (offline)", event.id
            )
        else:
            outcome, html = run_http(
                lambda url=base_url: vlr.fetch_page(
                    url, force_refresh=True, db_path=db_path
                ),
                base_url,
            )
            if outcome == "ok":
                listing_pages_html.append(html)
            elif outcome == "failed":
                entry["failed"] += 1
                failed_urls.append(base_url)
            elif outcome == "disallowed":
                entry["disallowed"] += 1
                disallowed_urls.append(base_url)
            else:
                halted = outcome
        if halted is not None:
            break

        # Step 2: pagination pages for distinct page numbers > 1.
        if listing_pages_html:
            for href in _collect_pagination_hrefs(
                listing_pages_html[0], event.id
            ):
                page_url = vlr.BASE_URL + href
                page_html = None
                if not args.refresh_listings:
                    page_html = cache.get_cached_page(
                        page_url, db_path=db_path
                    )
                if page_html is not None:
                    listing_pages_html.append(page_html)
                    continue
                if args.offline:
                    continue
                outcome, html = run_http(
                    lambda url=page_url: vlr.fetch_page(
                        url, force_refresh=True, db_path=db_path
                    ),
                    page_url,
                )
                if outcome == "ok":
                    listing_pages_html.append(html)
                elif outcome == "failed":
                    entry["failed"] += 1
                    failed_urls.append(page_url)
                elif outcome == "disallowed":
                    entry["disallowed"] += 1
                    disallowed_urls.append(page_url)
                else:
                    halted = outcome
                    break
        entry["listing_pages"] = len(listing_pages_html)
        if halted is not None:
            break

        # Step 3: parse and de-duplicate every listing page's cards.
        items, unparseable = _collect_listing_items(listing_pages_html)
        entry["unparseable_cards"] = unparseable
        entry["listed"] = len(items)

        # Step 4: serve every match from cache, page cache, or HTTP.
        for item in items:
            url = vlr.BASE_URL + item.url
            try:
                cached_match = cache.get_cached_match(
                    item.match_id, db_path=db_path
                )
            except IllegalScoreError:
                entry["failed"] += 1
                failed_urls.append(url)
                continue
            if cached_match is not None:
                entry["cached"] += 1
                _record_observed(entry, cached_match)
                continue
            if args.listings_only:
                entry["pending"] += 1
                continue
            if cache.get_cached_page(url, db_path=db_path) is not None:
                try:
                    match = vlr.get_match(url, db_path=db_path)
                except vlr.VlrBlockedError:
                    halted = "blocked"
                    break
                except _RECOVERABLE_EXCEPTIONS:
                    entry["failed"] += 1
                    failed_urls.append(url)
                    continue
                entry["parsed_from_cache"] += 1
                _record_observed(entry, match)
                continue
            if args.offline:
                entry["pending"] += 1
                continue
            outcome, match = run_http(
                lambda url=url: vlr.get_match(url, db_path=db_path), url
            )
            if outcome == "ok":
                entry["fetched"] += 1
                _record_observed(entry, match)
            elif outcome == "failed":
                entry["failed"] += 1
                failed_urls.append(url)
            elif outcome == "disallowed":
                entry["disallowed"] += 1
                disallowed_urls.append(url)
            else:
                halted = outcome
                break
        if halted is not None:
            break
        write_progress("running")

    if halted is not None:
        state = halted
    elif args.listings_only:
        state = "listings_only"
    elif args.offline:
        state = "offline"
    else:
        state = "complete"
    write_progress(state)

    totals = _compute_totals(entries)
    logger.info(
        "summary: state=%s fetches=%d/%d listed=%d cached=%d fetched=%d "
        "parsed_from_cache=%d pending=%d failed=%d disallowed=%d "
        "unparseable_cards=%d",
        state,
        http_fetches,
        args.max_fetches,
        totals["listed"],
        totals["cached"],
        totals["fetched"],
        totals["parsed_from_cache"],
        totals["pending"],
        totals["failed"],
        totals["disallowed"],
        totals["unparseable_cards"],
    )
    if state == "blocked":
        return 5
    if state == "capped":
        return 6
    if state in ("listings_only", "offline"):
        return 0
    if totals["failed"] > 0:
        return 1
    if totals["disallowed"] > 0:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
