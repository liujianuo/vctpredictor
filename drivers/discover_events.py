"""Discover VCT events from vlr.gg season hubs into the registry (P36).

Walks each relevant season's hub page (``/vct-<season>``), parses the
event cards, classifies them through the human-edited discovery policy
(``event_discovery.json``) and merges the tracked events into the
committed registry (``tracked_events.json``). Discovery is fail-soft:
a hub fetch error or an empty hub logs a WARNING, leaves that season's
registry entries untouched and still exits ``0`` so a pre-match forecast
window is never lost to a hub hiccup. The registry is cumulative, so a
stale run is safe.

Exit codes:

- ``0`` — discovery completed (including fail-soft hub errors and empty
  hubs).
- ``2`` — policy/registry/argument error, or the robots.txt fetch
  failed. Nothing was written and no hub was fetched.
- ``3`` — at least one hub URL was disallowed by robots.txt. Other
  seasons were still processed and the registry was updated with their
  results.
- ``5`` — vlr.gg blocked or rate-limited a request (403/429 or repeated
  5xx). The run stopped immediately without writing the registry and
  must **not** be retried.

Offline mode (``--hub-html SEASON=PATH``) reads recorded HTML files and
makes no HTTP requests at all; only the listed seasons are processed.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path

from drivers import event_registry as er
from scraper import events as scraper_events
from scraper import vlr

logger = logging.getLogger(__name__)


def _parse_today(value: str) -> date:
    """Parse a ``YYYY-MM-DD`` ``--today`` value into a date.

    Args:
        value: The raw command-line string.

    Returns:
        The parsed :class:`datetime.date`.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a valid ISO
            date string.
    """
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid date {value!r}: expected YYYY-MM-DD"
        ) from exc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the discover_events.py command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with attributes ``policy`` (str),
        ``registry`` (str), ``today`` (datetime.date), ``hub_html``
        (list[str], the raw ``SEASON=PATH`` repeatable values),
        ``dry_run`` (bool) and ``summary`` (str or None).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior,
            e.g. a bad ``--today`` date).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Discover VCT events from vlr.gg season hubs and update the "
            "tracked-events registry."
        )
    )
    parser.add_argument(
        "--policy",
        default=str(er.DEFAULT_POLICY_PATH),
        help=(
            "path to the discovery policy JSON "
            f"(default: {er.DEFAULT_POLICY_PATH})"
        ),
    )
    parser.add_argument(
        "--registry",
        default=str(er.DEFAULT_REGISTRY_PATH),
        help=(
            "path to the tracked-events registry JSON "
            f"(default: {er.DEFAULT_REGISTRY_PATH})"
        ),
    )
    parser.add_argument(
        "--today",
        type=_parse_today,
        default=datetime.now(timezone.utc).date(),  # noqa: UP017
        help="date used for the season scan window (default: UTC today)",
    )
    parser.add_argument(
        "--hub-html",
        action="append",
        default=[],
        metavar="SEASON=PATH",
        help=(
            "offline mode: read the hub HTML for SEASON from PATH "
            "(repeatable); makes no HTTP requests and processes only "
            "the listed seasons"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="compute and log the diff without writing the registry",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help=(
            "append a markdown summary block to this file (default: "
            "GITHUB_STEP_SUMMARY when set, else no summary)"
        ),
    )
    return parser.parse_args(argv)


def _parse_hub_html_args(
    values: Sequence[str],
) -> tuple[dict[int, Path], str | None]:
    """Parse repeatable ``SEASON=PATH`` offline arguments.

    Args:
        values: The raw ``--hub-html`` argument strings.

    Returns:
        A ``(mapping, error)`` tuple: on success the mapping is
        ``{season: Path}`` and ``error`` is ``None``; on the first bad
        value the mapping is empty and ``error`` describes it.

    Raises:
        Nothing.
    """
    result: dict[int, Path] = {}
    for value in values:
        if "=" not in value:
            return {}, f"--hub-html must be SEASON=PATH, got {value!r}"
        season_text, path_text = value.split("=", 1)
        try:
            season = int(season_text)
        except ValueError:
            return {}, f"invalid season in --hub-html {value!r}"
        if season <= 0 or not path_text:
            return {}, f"invalid --hub-html value {value!r}"
        if season in result:
            return {}, f"duplicate --hub-html season {season}"
        result[season] = Path(path_text)
    return result, None


def _write_summary(path: str | None, block: str) -> None:
    """Append a markdown summary block to ``path`` when given.

    Args:
        path: The summary file path, or ``None`` to do nothing.
        block: The markdown text to append.

    Returns:
        Nothing.

    Raises:
        OSError: If the file cannot be opened or written (propagated
            so a broken summary path is visible).
    """
    if path is None:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(block)


def _summary_block(
    seasons: Sequence[int],
    tracked_count: int,
    added: Sequence[int],
    removed: Sequence[int],
    status_changed: Sequence[int],
    unclassified: Sequence[tuple[int, str]],
    warnings: Sequence[str],
) -> str:
    """Format the markdown summary block for one discovery run.

    Args:
        seasons: The seasons scanned this run.
        tracked_count: Number of events in the merged registry.
        added: Ids newly present in the registry.
        removed: Ids removed from the registry (denied).
        status_changed: Ids whose status changed in this run.
        unclassified: ``(id, title)`` pairs reported as unclassified.
        warnings: Fail-soft warning strings collected this run.

    Returns:
        The markdown block text, ending with a newline.

    Raises:
        Nothing.
    """
    def _ids(values: Sequence[int]) -> str:
        """Format a list of ids for the summary.

        Args:
            values: The ids to format.

        Returns:
            Comma-separated ids, or ``"(none)"`` when empty.

        Raises:
            Nothing.
        """
        return ", ".join(str(v) for v in values) if values else "(none)"

    lines = [
        "## Event discovery",
        "",
        f"- Seasons scanned: {_ids(seasons)}",
        f"- Tracked events: {tracked_count}",
        f"- Added: {_ids(added)}",
        f"- Removed: {_ids(removed)}",
        f"- Status changes: {_ids(status_changed)}",
    ]
    if unclassified:
        lines.append("- Unclassified (not tracked):")
        for event_id, title in unclassified:
            lines.append(f"  - {event_id} {title}")
    else:
        lines.append("- Unclassified (not tracked): (none)")
    if warnings:
        lines.append("- Warnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")
    return "\n".join(lines) + "\n\n"


def main(
    argv: Sequence[str] | None = None,
    *,
    sleep=time.sleep,
) -> int:
    """Run event discovery end to end.

    Loads the policy and the existing registry, scans the relevant
    season hubs (online via vlr.gg with robots gating and polite
    delays, or offline from ``--hub-html`` files), classifies and
    merges the cards, writes the registry when its content changed
    (unless ``--dry-run``) and appends the summary block.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.
        sleep: Callable used for the polite delay between hub fetches;
            injectable so tests can count calls without waiting.

    Returns:
        ``0`` on success (including fail-soft hub errors and empty
        hubs); ``2`` on policy/registry/argument error or a robots.txt
        fetch failure; ``3`` if any hub URL was disallowed by
        robots.txt; ``5`` if vlr.gg blocked or rate-limited a request
        (do not retry; the registry was not written).

    Raises:
        OSError: If writing the registry
            (``event_registry.write_registry_if_changed``) or appending
            the summary block (``_write_summary``) fails. These are
            real environment failures and are deliberately not turned
            into exit codes.
        SystemExit: On invalid arguments (propagated from
            ``parse_args``). Expected failure modes are converted to
            exit codes, not raised.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    hub_html, html_error = _parse_hub_html_args(args.hub_html)
    if html_error is not None:
        logger.error("%s", html_error)
        return 2

    try:
        policy = er.load_policy(args.policy)
    except er.EventRegistryError as exc:
        logger.error("invalid event discovery policy: %s", exc)
        return 2

    registry_path = Path(args.registry)
    existing: tuple[er.TrackedEvent, ...] = ()
    if registry_path.exists():
        try:
            existing = er.load_registry(registry_path)
        except er.EventRegistryError as exc:
            logger.error("invalid tracked-events registry: %s", exc)
            return 2

    offline = bool(args.hub_html)
    if offline:
        seasons = sorted(hub_html)
    else:
        seasons = list(
            range(
                max(policy.min_season, args.today.year),
                args.today.year + 2,
            )
        )

    discovered: list[er.TrackedEvent] = []
    unclassified: list[tuple[int, str]] = []
    warnings: list[str] = []
    disallowed_seasons: list[int] = []
    robots_parser = None
    hub_fetches = 0
    if offline:
        html_by_season: dict[int, str] = {}
        for season in seasons:
            path = hub_html[season]
            try:
                html_by_season[season] = path.read_text(encoding="utf-8")
            except OSError as exc:
                logger.error(
                    "cannot read --hub-html for season %s (%s): %s",
                    season,
                    path,
                    exc,
                )
                return 2
    else:
        vlr.reset_block_tracking()
        try:
            robots_parser = vlr.fetch_robots_parser()
        except vlr.VlrBlockedError as exc:
            logger.error(
                "stopping immediately: vlr.gg blocked or rate-limited "
                "the robots.txt fetch (%s); do not retry",
                exc,
            )
            return 5
        except vlr.VlrFetchError as exc:
            logger.error(
                "aborting: could not fetch robots.txt (%s); not "
                "discovering events without knowing the rules",
                exc,
            )
            return 2
        html_by_season = {}

    for season in seasons:
        if offline:
            html = html_by_season[season]
        else:
            url = scraper_events.season_hub_url(
                policy.hub_url_template, season
            )
            try:
                vlr.assert_allowed(url, robots_parser)
            except vlr.VlrRobotsError as exc:
                logger.error(
                    "robots.txt disallows %s: %s; skipping season %s",
                    url,
                    exc,
                    season,
                )
                disallowed_seasons.append(season)
                continue
            if hub_fetches > 0:
                sleep(vlr.POLITE_DELAY_SECONDS)
            hub_fetches += 1
            try:
                html = vlr.fetch_page(url, use_cache=False)
            except vlr.VlrBlockedError as exc:
                logger.error(
                    "stopping immediately: vlr.gg blocked or rate-limited "
                    "the hub fetch (%s); registry not written; do not "
                    "retry",
                    exc,
                )
                return 5
            except vlr.VlrFetchError as exc:
                logger.warning(
                    "hub fetch failed for season %s (%s): %s; "
                    "keeping previous registry entries",
                    season,
                    url,
                    exc,
                )
                warnings.append(
                    f"season {season}: hub fetch failed ({exc})"
                )
                continue
        cards = scraper_events.parse_season_event_cards(html)
        if not cards:
            logger.warning(
                "season %s hub has no event cards; keeping previous "
                "registry entries",
                season,
            )
            warnings.append(f"season {season}: hub has no event cards")
            continue
        for card in cards:
            try:
                event = er.classify_card(card, policy, season)
                if event is not None:
                    discovered.append(event)
                elif er.is_unclassified(card, season, policy):
                    unclassified.append((card.id, card.title))
            except er.EventRegistryError as exc:
                logger.error("invalid event discovery policy: %s", exc)
                return 2

    merged = er.merge_registry(existing, discovered, policy)
    existing_by_id = {event.id: event for event in existing}
    merged_by_id = {event.id: event for event in merged}
    added = sorted(set(merged_by_id) - set(existing_by_id))
    removed = sorted(set(existing_by_id) - set(merged_by_id))
    status_changed = sorted(
        event_id
        for event_id, event in merged_by_id.items()
        if event_id in existing_by_id
        and existing_by_id[event_id].status != event.status
    )
    logger.info(
        "discovery: added=%s removed=%s status_changed=%s",
        added,
        removed,
        status_changed,
    )
    if not args.dry_run:
        er.write_registry_if_changed(registry_path, merged)
    else:
        logger.info("dry-run: registry not written")

    unclassified.sort()
    summary_path = args.summary
    if summary_path is None:
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY") or None
    _write_summary(
        summary_path,
        _summary_block(
            seasons,
            len(merged),
            added,
            removed,
            status_changed,
            unclassified,
            warnings,
        ),
    )
    if disallowed_seasons:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
