"""Command-line upcoming-fixture scraper (roadmap P17).

Resolves the scheduled (not yet played) vlr.gg matches for the
configured upcoming event URLs and writes them to
``<output-dir>/<version>/upcoming_fixtures.json`` in the exact D2/D3
record shape the P5 export already reads. It deliberately uses the
*uncached* resolver (:func:`scraper.upcoming.get_upcoming_fixtures`),
so a schedule or an about-to-play match is never poisoned by the M7
page/match cache.

Exit codes (all-or-nothing write, D9):

- ``0`` — every configured event URL was processed and the file was
  written (including the off-season ``"fixtures": []`` case).
- ``1`` — at least one event or individual match page failed with a
  fetch/parse error (retryable); nothing is written.
- ``2`` — the robots.txt fetch failed, so the run aborted before any
  event was touched; nothing is written; or a ``--tracked-events`` run
  found an invalid event registry/policy, in which case nothing is
  fetched and nothing is written.
- ``3`` — no fetch/parse failure, but at least one event or match page
  was disallowed by robots.txt (a policy stop, distinct from ``1`` so
  automation retrying on ``1`` never retries a policy-disallowed URL);
  nothing is written.
- ``5`` — vlr.gg blocked or rate-limited the run (HTTP 403 or 429 on
  robots.txt or a page, or ``MAX_CONSECUTIVE_5XX`` consecutive HTTP 5xx
  responses); the run stops immediately and nothing is written. Do not
  retry: notify and inspect vlr.gg before a manual run.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from drivers import event_registry as er
from scraper import cache, upcoming, vlr
from utils import config
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# D8: the output filename under <output-dir>/<version>/. P18 made this
# the export's default fixture input.
UPCOMING_FIXTURES_FILENAME = "upcoming_fixtures.json"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the scrape_fixtures.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]`` (argparse's standard behavior). Passed
            through explicitly so tests can exercise the flags without
            touching the process-wide ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with ten attributes:
        ``event_url`` (``list[str] | None``; ``None`` unless
        ``--event-url`` was given), ``output_dir`` (``str``, default
        ``"data"``), ``version`` (``str``, default ``"v1"``),
        ``select_version`` (``str | None``; the ``--select-version``
        policy key, where ``None`` means ``version``), ``out``
        (``str | None``; ``None`` means derive the path from
        ``output_dir``/``version``/``UPCOMING_FIXTURES_FILENAME``),
        ``tracked_events`` (``str | None``; the ``--tracked-events``
        registry path or ``None``), ``event_policy`` (``str``; the
        ``--event-policy`` policy path), ``tbd_out``
        (``str | None``; the ``--tbd-out`` sidecar path or ``None``
        when the sidecar is not requested), ``scope`` (``str | None``;
        the ``--scope`` config event-scope name, enabling the
        incremental state table, or ``None``) and ``incremental``
        (``bool``; ``True`` when ``--incremental`` was passed; requires
        ``--scope``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior,
            e.g. an unknown flag, ``--tracked-events`` combined with
            ``--event-url``, or ``--incremental`` without ``--scope``).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Resolve the configured upcoming vlr.gg matches and write "
            "upcoming_fixtures.json atomically to "
            "<output-dir>/<version>/, using no page/match cache."
        )
    )
    parser.add_argument(
        "--event-url",
        action="append",
        default=None,
        help=(
            "upcoming event listing URL to scrape; repeatable. Replaces "
            "the configured fixture_event_urls for this run."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "parent directory the version subdirectory lives under "
            f"(default: {DEFAULT_OUTPUT_DIR})"
        ),
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="output subdirectory name under --output-dir (default: v1)",
    )
    parser.add_argument(
        "--select-version",
        default=None,
        help=(
            "policy version key used to select tracked events; defaults "
            "to --version. The output path still follows --version"
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "explicit output path; overrides --output-dir/--version "
            "(default: <output-dir>/<version>/upcoming_fixtures.json)"
        ),
    )
    parser.add_argument(
        "--tracked-events",
        default=None,
        help=(
            "resolve the upcoming-match URLs of the tracked-events "
            "registry at this path, selected for --select-version "
            "(default --version); mutually exclusive with --event-url"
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
    parser.add_argument(
        "--tbd-out",
        default=None,
        help=(
            "optional path to write the timestamp-free TBD-fixture "
            "sidecar (schema_version 1); written only on success"
        ),
    )
    parser.add_argument(
        "--scope",
        default=None,
        help=(
            "config event-scope name whose cache DB stores the "
            "incremental upcoming_state table (P42 D14); omitted means "
            "no state is read or written"
        ),
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help=(
            "reuse fresh stored match outcomes and skip empty listings "
            "(P42 D16); requires --scope"
        ),
    )
    args = parser.parse_args(argv)
    if args.tracked_events is not None and args.event_url is not None:
        parser.error(
            "--tracked-events and --event-url are mutually exclusive"
        )
    if args.incremental and args.scope is None:
        parser.error("--incremental requires --scope")
    return args


def _atomic_write_json(path, payload) -> None:
    """Write a JSON payload atomically with the repo's formatting (D9).

    Serializes ``payload`` as ``json.dumps(..., indent=2, sort_keys=True)
    + "\n"``, writing to a temp file created in the target's directory
    and then ``os.replace``-ing it onto the target, so on any raise the
    pre-existing file is untouched and no stray temp file is left
    behind.

    Args:
        path: The destination file path; its parent directory is
            created if missing.
        payload: The JSON-serializable object to write.

    Returns:
        None.

    Raises:
        OSError: If the directory cannot be created, the temp file
            cannot be created/written, or the ``os.replace`` fails.
        TypeError: If ``path`` is not path-like or the payload is not
            JSON-serializable (propagated from ``json.dumps``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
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


def write_fixtures_file(
    path, run: upcoming.UpcomingRun, scraped_at: str, event_urls
) -> None:
    """Write a run's fixtures atomically to ``path`` (D9's write half).

    Serializes the payload
    ``{"fixtures": [...], "scraped_at": "...", "source_event_urls": [...]}``
    through :func:`_atomic_write_json`, so on any raise the
    pre-existing file is untouched and no stray temp file is left
    behind. This reimplements export D15 locally rather than importing
    a private driver helper (no driver-to-driver import).

    Args:
        path: The destination file path; its parent directory is
            created if missing.
        run: The :class:`scraper.upcoming.UpcomingRun` whose
            ``fixtures`` are serialized (one ``to_record()`` each).
        scraped_at: The naive-UTC ``isoformat(timespec="seconds")``
            timestamp recorded under the top-level ``scraped_at`` key.
        event_urls: The event URLs actually scraped this run, recorded
            under ``source_event_urls`` in iteration order.

    Returns:
        None.

    Raises:
        OSError: If the directory cannot be created, the temp file
            cannot be created/written, or the ``os.replace`` fails.
        TypeError: If ``path`` is not path-like or the payload is not
            JSON-serializable (propagated from ``json.dumps``).
    """
    payload = {
        "fixtures": [fixture.to_record() for fixture in run.fixtures],
        "scraped_at": scraped_at,
        "source_event_urls": list(event_urls),
    }
    _atomic_write_json(path, payload)


def write_tbd_file(path, run: upcoming.UpcomingRun) -> None:
    """Write a run's TBD-fixture sidecar atomically to ``path`` (D2).

    Serializes the timestamp-free payload
    ``{"schema_version": 1, "tbd_fixtures": [...]}`` through
    :func:`_atomic_write_json`. Each entry is a
    :meth:`scraper.upcoming.TbdFixture.to_record` dict (keys ``event``,
    ``match_id``, ``scheduled_at``); the payload contains no timestamp
    or team name, so the file changes only when the TBD schedule does.

    Args:
        path: The destination file path; its parent directory is
            created if missing.
        run: The :class:`scraper.upcoming.UpcomingRun` whose
            ``tbd_fixtures`` are serialized.

    Returns:
        None.

    Raises:
        OSError: If the directory cannot be created, the temp file
            cannot be created/written, or the ``os.replace`` fails.
        TypeError: If ``path`` is not path-like or the payload is not
            JSON-serializable (propagated from ``json.dumps``).
    """
    payload = {
        "schema_version": 1,
        "tbd_fixtures": [
            fixture.to_record() for fixture in run.tbd_fixtures
        ],
    }
    _atomic_write_json(path, payload)


def _build_summary(
    run: upcoming.UpcomingRun,
    total_events: int,
    *,
    written: bool,
    tbd_out: bool = False,
) -> str:
    """Build the one-line run summary shared by every exit path.

    Args:
        run: The resolved :class:`scraper.upcoming.UpcomingRun`.
        total_events: The number of event URLs configured for the run.
        written: ``True`` when the file was written (the success path),
            ``False`` on every failure path.
        tbd_out: ``True`` when ``--tbd-out`` was given, so the summary
            records how many TBD fixtures were captured.

    Returns:
        The formatted summary string, including the incremental
        ``fetched``/``reused``/``skipped_listings`` counters in
        incremental mode or ``mode full`` in full mode.

    Raises:
        Nothing; pure string formatting.
    """
    ok = total_events - len(run.failed_events) - len(run.disallowed_events)
    parts = [f"{ok}/{total_events} events ok"]
    if run.failed_events:
        parts.append(
            f"{len(run.failed_events)} failed ({', '.join(run.failed_events)})"
        )
    elif run.disallowed_events:
        parts.append("0 failed")
    if run.disallowed_events:
        parts.append(
            f"{len(run.disallowed_events)} disallowed by robots"
            f" ({', '.join(run.disallowed_events)})"
        )
    elif run.failed_events:
        parts.append("0 disallowed by robots")
    if written:
        parts.append(f"{len(run.fixtures)} fixtures written")
    else:
        parts.append(f"{len(run.fixtures)} fixtures resolved (not written)")
    for reason in sorted(run.excluded):
        parts.append(f"excluded {reason}={len(run.excluded[reason])}")
    if run.failed_matches:
        n = len(run.failed_matches)
        page_word = "page" if n == 1 else "pages"
        parts.append(f"{n} match {page_word} failed to fetch/parse")
    if run.disallowed_matches:
        n = len(run.disallowed_matches)
        page_word = "page" if n == 1 else "pages"
        parts.append(f"{n} match {page_word} disallowed by robots")
    if tbd_out:
        parts.append(f"{len(run.tbd_fixtures)} tbd fixtures recorded")
    if run.mode == "incremental":
        parts.append(
            f"incremental: {run.fetched_matches} fetched, "
            f"{run.reused_matches} reused, "
            f"{run.skipped_listings} empty listings skipped"
        )
    else:
        parts.append("mode full")
    return "; ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the upcoming-fixture scraper end to end.

    Logging is configured first, then the consecutive-5xx block counter
    is reset so this run's threshold starts from zero. The robots.txt
    parser is fetched once up front; if that fetch fails the run aborts
    with exit ``2`` before any event is touched, and if vlr.gg blocks
    or rate-limits it (``VlrBlockedError``) the run stops immediately
    with exit ``5``. The event URLs come from the repeatable
    ``--event-url`` flag when given, else from
    ``config.ACTIVE.fixture_event_urls`` (an empty list is a valid
    off-season state, logged at WARNING). The resolver runs once, and a
    single ``scraped_at`` (naive UTC, second precision) is computed for
    the write; a ``VlrBlockedError`` raised by the resolver stops the
    run immediately with exit ``5`` and no further requests are made.
    On success (no failed/disallowed events or matches) the fixtures
    file is written atomically, then (when ``--tbd-out`` was given) the
    TBD-fixture sidecar is written atomically after it, and exit ``0``
    returned; on fetch/parse failures exit ``1``; on an ``OSError``
    while writing either output file (e.g. a full disk or a read-only
    directory) exit ``1`` too; on robots-disallowed-only exit ``3`` —
    nothing is written in any nonzero case, so any existing fixtures
    file or sidecar is left untouched and no new file is created on a
    blocked run.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``. When ``--tracked-events``
            is passed, the registry and policy are loaded before any
            HTTP; an ``EventRegistryError`` logs and returns ``2``
            without fetching robots.txt or writing anything, and
            otherwise the URL list is ``fixture_scrape_urls`` of the
            events selected for ``--version`` (an empty list takes the
            existing off-season path). When ``--tbd-out PATH`` is
            passed, the timestamp-free TBD sidecar is written there
            only after the fixtures file succeeds, and the success
            summary includes the TBD count. When ``--scope NAME`` is
            passed, ``NAME`` is resolved in ``config.ACTIVE.event_scopes``
            (an unknown scope logs and returns ``2`` before any HTTP);
            the scope's cache DB is read for incremental state up front
            and state updates are written there only on the success
            path. ``--incremental`` (requires ``--scope``) reuses fresh
            stored outcomes and skips recently-empty listings.

    Returns:
        ``0`` on success, ``1`` on a fetch/parse failure or an
        ``OSError``/sqlite error while writing the fixtures file, TBD
        sidecar or state, ``2`` on robots.txt fetch failure, an unknown
        ``--scope``, an unreadable state DB, or an invalid
        tracked-events registry/policy, ``3`` on robots-disallowed-only,
        ``5`` when vlr.gg blocks or rate-limits the run (do not retry).

    Raises:
        Nothing; all expected failure modes are converted to exit
            codes. Programming errors (e.g. a bug in the resolver)
            propagate as normal exceptions rather than being swallowed.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    scope = None
    state_rows: dict[str, dict] | None = None
    if args.scope is not None:
        scopes = config.ACTIVE.event_scopes
        scope = scopes.get(args.scope)
        if scope is None:
            logger.error(
                "unknown --scope %r; known scopes: %s",
                args.scope,
                ", ".join(sorted(scopes)) or "(none configured)",
            )
            return 2
        try:
            state_rows = cache.get_upcoming_state(
                None, db_path=scope.cache_db
            )
        except (OSError, sqlite3.Error) as exc:
            logger.error(
                "could not read upcoming state from %s: %s; nothing "
                "scraped or written",
                scope.cache_db,
                exc,
            )
            return 2

    tracked_urls: tuple[str, ...] | None = None
    if args.tracked_events is not None:
        try:
            policy = er.load_policy(args.event_policy)
            registry = er.load_registry(args.tracked_events)
            select_version = (
                args.select_version
                if args.select_version is not None
                else args.version
            )
            selected = er.select_events(registry, policy, select_version)
        except er.EventRegistryError as exc:
            logger.error(
                "aborting: invalid event registry or policy (%s); "
                "nothing scraped or written",
                exc,
            )
            return 2
        tracked_urls = er.fixture_scrape_urls(selected)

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

    if tracked_urls is not None:
        event_urls = tracked_urls
    elif args.event_url is not None:
        event_urls = tuple(args.event_url)
    else:
        event_urls = config.ACTIVE.fixture_event_urls

    if not event_urls:
        logger.warning(
            "no fixture event URLs configured; writing an empty fixture list"
        )

    try:
        if scope is None:
            run = upcoming.get_upcoming_fixtures(
                event_urls, robots_parser
            )
        else:
            run = upcoming.get_upcoming_fixtures(
                event_urls,
                robots_parser,
                state=state_rows or {},
                mode="incremental" if args.incremental else "full",
            )
    except vlr.VlrBlockedError as exc:
        logger.error(
            "stopping immediately: vlr.gg blocked or rate-limited the "
            "fixture scrape (%s); no further requests will be made; "
            "nothing written; do not retry",
            exc,
        )
        return 5
    # `timezone.utc` (not the 3.11+ `UTC` alias) keeps Python 3.10 parity
    # with ci.yml / refresh.yml; ruff's UP017 disagrees, so it is suppressed.
    scraped_at = datetime.now(timezone.utc).replace(  # noqa: UP017
        tzinfo=None, microsecond=0
    ).isoformat(timespec="seconds")

    if run.failed_events or run.failed_matches:
        logger.warning(
            "summary: %s",
            _build_summary(
                run, len(event_urls), written=False,
                tbd_out=args.tbd_out is not None,
            ),
        )
        return 1
    if run.disallowed_events or run.disallowed_matches:
        logger.warning(
            "summary: %s",
            _build_summary(
                run, len(event_urls), written=False,
                tbd_out=args.tbd_out is not None,
            ),
        )
        return 3

    out_path = (
        Path(args.out)
        if args.out is not None
        else Path(args.output_dir) / args.version / UPCOMING_FIXTURES_FILENAME
    )
    try:
        write_fixtures_file(out_path, run, scraped_at, event_urls)
    except OSError as exc:
        logger.error(
            "could not write %s: %s; summary: %s",
            out_path,
            exc,
            _build_summary(
                run, len(event_urls), written=False,
                tbd_out=args.tbd_out is not None,
            ),
        )
        return 1
    if args.tbd_out is not None:
        try:
            write_tbd_file(args.tbd_out, run)
        except OSError as exc:
            logger.error(
                "could not write %s: %s; summary: %s",
                args.tbd_out,
                exc,
                _build_summary(
                    run, len(event_urls), written=False,
                    tbd_out=True,
                ),
            )
            return 1
        logger.info(
            "wrote %d tbd fixture(s) to %s",
            len(run.tbd_fixtures),
            args.tbd_out,
        )
    if scope is not None and run.state_updates:
        try:
            cache.set_upcoming_state(
                run.state_updates, db_path=scope.cache_db
            )
        except (OSError, sqlite3.Error) as exc:
            logger.error(
                "could not write upcoming state to %s: %s; summary: %s",
                scope.cache_db,
                exc,
                _build_summary(
                    run, len(event_urls), written=False,
                    tbd_out=args.tbd_out is not None,
                ),
            )
            return 1
    logger.info(
        "summary: %s",
        _build_summary(
            run, len(event_urls), written=True,
            tbd_out=args.tbd_out is not None,
        ),
    )
    logger.info("wrote %d fixture(s) to %s", len(run.fixtures), out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
