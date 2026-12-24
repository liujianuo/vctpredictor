"""Offline backfill driver: re-parse cached matches for player IDs and
series stage (M43a, M47.1d).

Runs :func:`scraper.vlr.reparse_cached_matches` over the local SQLite
page/match cache and logs the resulting :class:`ReparseSummary`. It
never fetches from the network — every row is re-parsed from its
already-cached page HTML, so an existing cache gains the M43a
``player_id`` column and the M47.1d ``series_stage`` field without a
single request to vlr.gg.

Runbook: ``python -m drivers.reparse_cache``, then
``scripts/pipeline.sh retrain`` (materialise then emits ``player_id``
and ``series_stage``; ``report.json`` gains
``player_rows_missing_id``). For a cache with match pages that never
produced a ``matches`` row (e.g. the tier-2 cache after the M55b2
parser fixes), run ``python -m drivers.reparse_cache --scope tier2
--include-unmatched --tolerate-final-map-errors`` before materialise:
it walks cached page URLs that are match pages but have no row, writes
the newly parseable ones and skips the rest; still zero HTTP.

The final-page map tolerance is opt-in and off by default: the live
pipeline calls this driver without either flag, so a live re-parse
stays strict and a layout change keeps failing loudly. Only the
offline backfill above passes ``--tolerate-final-map-errors``, which
applies to both the existing-row loop and the unmatched-page loop.

Exit codes:

- ``0`` — no re-parse failed. A nonzero ``missing_page`` count is only
  a warning (those rows keep ``player_id=None`` and M43b surfaces
  them). Unmatched-page failures with ``--include-unmatched`` never
  change the exit code (they were never rows).
- ``1`` — at least one re-parse failed (a corrupt cached row or an
  unparseable page); those rows are left untouched.
- ``2`` — the cache contains zero matches, which is almost certainly a
  wrong ``--db-path``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from scraper import vlr
from utils import config

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the reparse_cache.py command line.

    Args:
        argv: The argument list to parse; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``db_path`` (``str | None``, the
        cache database path; ``None`` means ``scraper.cache``'s own
        default), ``scope`` (``str | None``, a
        ``config.event_scopes`` name whose configured ``cache_db`` is
        used; mutually exclusive with ``--db-path``), and
        ``include_unmatched`` (``bool``, ``True`` when
        ``--include-unmatched`` was passed: also recover cached
        match-page URLs that have no ``matches`` row), and
        ``tolerate_final_map_errors`` (``bool``, ``True`` when
        ``--tolerate-final-map-errors`` was passed: drop invalid map
        blocks on final pages instead of failing the parse; offline
        backfill only, default ``False``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behaviour,
            including passing both ``--db-path`` and ``--scope``).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Re-parse every cached match from its cached page HTML to "
            "backfill player_id and series_stage (M47.1d), without "
            "touching the network."
        )
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--db-path",
        default=None,
        help=(
            "path to the cache SQLite database (default: scraper.cache's "
            "own default)"
        ),
    )
    source.add_argument(
        "--scope",
        default=None,
        help=(
            "resolve the cache database path from this "
            "config.event_scopes entry; mutually exclusive with "
            "--db-path"
        ),
    )
    parser.add_argument(
        "--include-unmatched",
        action="store_true",
        help=(
            "also parse cached match-page URLs that have no matches "
            "row yet and write the ones that now parse"
        ),
    )
    parser.add_argument(
        "--tolerate-final-map-errors",
        action="store_true",
        help=(
            "opt in to dropping invalid map blocks on a finished "
            "final page instead of failing the parse (offline "
            "backfill only; off by default)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the player-ID/series-stage reparse backfill and return the
    exit code.

    Args:
        argv: The argument list; ``None`` uses ``sys.argv[1:]``. When
            ``--scope`` is given, the cache path is the configured
            ``cache_db`` of that ``config.event_scopes`` entry. The
            ``--include-unmatched`` and ``--tolerate-final-map-errors``
            flags are forwarded to
            :func:`scraper.vlr.reparse_cached_matches`; both default
            off, so the live pipeline stays strict.

    Returns:
        ``0`` on success (``missing_page`` alone is a warning; unmatched
        failures never change the exit code), ``1`` when any existing
        row re-parse failed, ``2`` when the cache is empty or
        ``--scope`` names an unknown scope (nothing was reparsed).

    Raises:
        sqlite3.OperationalError: If the cache database cannot be
            opened or queried (propagated from
            :func:`scraper.vlr.reparse_cached_matches`).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )

    db_path = args.db_path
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
        db_path = str(scope.cache_db)
    summary = vlr.reparse_cached_matches(
        db_path=db_path,
        include_unmatched=args.include_unmatched,
        tolerate_final_map_errors=args.tolerate_final_map_errors,
    )
    if args.include_unmatched:
        logger.info(
            "reparse summary: reparsed=%d missing_page=%d failed=%d "
            "recovered=%d unmatched_failed=%d skipped_non_match=%d",
            summary.reparsed,
            summary.missing_page,
            summary.failed,
            summary.recovered,
            summary.unmatched_failed,
            summary.skipped_non_match,
        )
    else:
        logger.info(
            "reparse summary: reparsed=%d missing_page=%d failed=%d",
            summary.reparsed,
            summary.missing_page,
            summary.failed,
        )
    if summary.failed_ids:
        logger.warning(
            "failed match ids: %s", ", ".join(summary.failed_ids)
        )
    if summary.unmatched_failed_urls:
        logger.warning(
            "unmatched failed page urls: %s",
            ", ".join(summary.unmatched_failed_urls),
        )
    if summary.missing_page:
        logger.warning(
            "%d cached match(es) have no cached page HTML; their "
            "player_id stays None",
            summary.missing_page,
        )

    total = (
        summary.reparsed
        + summary.missing_page
        + summary.failed
        + summary.recovered
    )
    if total == 0:
        logger.error(
            "cache contains zero matches; is --db-path correct? "
            "(a new empty database may have been created at that path)"
        )
        return 2
    if summary.failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
