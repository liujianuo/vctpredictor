"""Tests for the M43a player-ID backfill (``scraper.vlr`` +
``drivers.reparse_cache``).

Every test uses a tmp SQLite cache through ``scraper.cache``'s own
``db_path`` accessors; no network is involved (``fetch_page`` is
monkeypatched to raise).
"""

import logging
from pathlib import Path

from drivers import reparse_cache
from scraper import cache, vlr

FIXTURES = Path(__file__).parent / "fixtures"
MATCH_HTML = (FIXTURES / "match_page.html").read_text(encoding="utf-8")


def _parse(url: str):
    """Parse ``match_page.html`` under a given URL (sets the match id).

    Args:
        url: The match URL; its numeric id becomes ``match.match_id``.

    Returns:
        The parsed :class:`scraper.models.Match`.

    Raises:
        vlr.VlrParseError: If the fixture cannot be parsed (a test bug).
    """
    return vlr.parse_match(MATCH_HTML, url)


def _strip_player_ids(match):
    """Set every player's ``player_id`` to ``None`` on a match, in place.

    Args:
        match: The match to mutate.

    Returns:
        The same (mutated) match.

    Raises:
        Nothing.
    """
    for map_result in match.maps:
        for player in map_result.player_stats:
            player.player_id = None
    return match


def test_reparse_restores_ids_and_reports_missing_and_failed(
    tmp_path, monkeypatch
):
    # Seed three cached matches, each with player IDs stripped so
    # "untouched" is distinguishable from "re-parsed": match 1 has a
    # page (re-parsed -> IDs restored), match 2 has no cached page
    # (missing_page, row untouched), match 3 has garbage HTML (failed,
    # row untouched). The backfill must never touch the network.
    db_path = str(tmp_path / "cache.sqlite3")

    match1 = _strip_player_ids(_parse("https://www.vlr.gg/1/x"))
    cache.set_cached_page(match1.url, MATCH_HTML, db_path)
    cache.set_cached_match(match1, db_path)

    match2 = _strip_player_ids(_parse("https://www.vlr.gg/2/x"))
    cache.set_cached_match(match2, db_path)  # no page

    match3 = _strip_player_ids(_parse("https://www.vlr.gg/3/x"))
    cache.set_cached_page(match3.url, "not html", db_path)
    cache.set_cached_match(match3, db_path)

    match2_before = match2.to_dict()
    match3_before = match3.to_dict()

    def boom(*args, **kwargs):
        raise AssertionError("network must not be touched")

    monkeypatch.setattr(vlr, "fetch_page", boom)

    summary = vlr.reparse_cached_matches(db_path)
    assert summary.reparsed == 1
    assert summary.missing_page == 1
    assert summary.failed == 1
    assert summary.failed_ids == ("3",)

    restored = cache.get_cached_match("1", db_path)
    assert restored is not None
    assert restored.maps[0].player_stats[0].player_id == "8369"

    # The missing-page and failed rows are byte-for-byte untouched (their
    # player IDs are still None, with the same maps).
    untouched2 = cache.get_cached_match("2", db_path)
    untouched3 = cache.get_cached_match("3", db_path)
    assert untouched2 is not None and untouched2.to_dict() == match2_before
    assert untouched3 is not None and untouched3.to_dict() == match3_before


# Reparse backfills series_stage from cached page HTML.
def test_reparse_backfills_series_stage(tmp_path):
    db_path = str(tmp_path / "cache.sqlite3")
    match = _parse("https://www.vlr.gg/1/x")
    match.series_stage = None
    cache.set_cached_page(match.url, MATCH_HTML, db_path)
    cache.set_cached_match(match, db_path)
    summary = vlr.reparse_cached_matches(db_path)
    assert summary.reparsed == 1
    assert summary.failed == 0
    restored = cache.get_cached_match("1", db_path)
    assert restored is not None
    assert restored.series_stage == "Group Stage: Week 1"


def test_driver_exit_codes(tmp_path, monkeypatch):
    # Exit 2 for an empty cache; 0 for a clean run and for a
    # missing-page-only run; 1 when any match fails.
    db_path = str(tmp_path / "cache.sqlite3")
    assert reparse_cache.main(["--db-path", db_path]) == 2

    match1 = _strip_player_ids(_parse("https://www.vlr.gg/1/x"))
    cache.set_cached_page(match1.url, MATCH_HTML, db_path)
    cache.set_cached_match(match1, db_path)
    assert reparse_cache.main(["--db-path", db_path]) == 0

    # A second match with no page: missing_page is a warning, not a
    # failure, so the exit stays 0.
    match2 = _parse("https://www.vlr.gg/2/x")
    cache.set_cached_match(match2, db_path)
    assert reparse_cache.main(["--db-path", db_path]) == 0

    # A third with garbage HTML: failed -> exit 1.
    match3 = _parse("https://www.vlr.gg/3/x")
    cache.set_cached_page(match3.url, "not html", db_path)
    cache.set_cached_match(match3, db_path)
    assert reparse_cache.main(["--db-path", db_path]) == 1


def test_driver_logs_summary(tmp_path, caplog):
    # A clean run logs the summary counts.
    db_path = str(tmp_path / "cache.sqlite3")
    match1 = _strip_player_ids(_parse("https://www.vlr.gg/1/x"))
    cache.set_cached_page(match1.url, MATCH_HTML, db_path)
    cache.set_cached_match(match1, db_path)
    caplog.set_level(logging.INFO)
    assert reparse_cache.main(["--db-path", db_path]) == 0
    assert "reparsed=1" in caplog.text


def test_scope_resolves_configured_cache_db(tmp_path, monkeypatch):
    # --scope world passes the configured cache path to the reparse.
    from utils import config

    calls = []

    def fake_reparse(
        db_path=None,
        *,
        include_unmatched=False,
        tolerate_final_map_errors=False,
    ):
        """Record the db_path and flags and return a clean summary.

        Args:
            db_path: The cache database path forwarded by the driver.
            include_unmatched: Whether the driver passed the flag.
            tolerate_final_map_errors: Whether the driver passed the
                opt-in tolerance flag.

        Returns:
            A :class:`vlr.ReparseSummary` with zero counts.

        Raises:
            Nothing.
        """
        calls.append(
            (db_path, include_unmatched, tolerate_final_map_errors)
        )
        return vlr.ReparseSummary(
            reparsed=0, missing_page=0, failed=0, failed_ids=()
        )

    monkeypatch.setattr(vlr, "reparse_cached_matches", fake_reparse)
    code = reparse_cache.main(["--scope", "world"])
    scope = config.load_config().event_scopes["world"]
    assert code == 2  # zero matches in the fake summary
    assert calls == [(str(scope.cache_db), False, False)]


def test_scope_and_db_path_are_mutually_exclusive():
    # Passing both flags is an argparse error.
    import pytest

    with pytest.raises(SystemExit):
        reparse_cache.parse_args(
            ["--db-path", "a.sqlite3", "--scope", "world"]
        )


def test_unknown_scope_returns_2_and_does_not_reparse(caplog):
    # An unknown scope logs an error, returns 2 and calls no reparse.
    import logging

    from utils import config

    calls = []

    def fake_reparse(
        db_path=None,
        *,
        include_unmatched=False,
        tolerate_final_map_errors=False,
    ):
        """Fail if called; the driver must reject the scope first.

        Args:
            db_path: Unused; the test expects no call.
            include_unmatched: Unused; the test expects no call.
            tolerate_final_map_errors: Unused; the test expects no
                call.

        Returns:
            Never returns.

        Raises:
            AssertionError: Always, when called.
        """
        calls.append(db_path)
        raise AssertionError("reparse must not be called")

    caplog.set_level(logging.ERROR)
    import drivers.reparse_cache as mod

    old = mod.vlr.reparse_cached_matches
    mod.vlr.reparse_cached_matches = fake_reparse
    try:
        scope_names = set(config.ACTIVE.event_scopes)
        assert "nope" not in scope_names
        assert reparse_cache.main(["--scope", "nope"]) == 2
    finally:
        mod.vlr.reparse_cached_matches = old
    assert calls == []
    assert "unknown --scope" in caplog.text


# --------------------------------------------------------------------------
# M55b2: unmatched cached match pages (task 156)
# --------------------------------------------------------------------------

T2_PLACEHOLDER = "match_page_t2_placeholder_decider.html"
T2_FORFEIT = "tier2_match_page_forfeit.html"
PLACEHOLDER_URL = (
    "https://www.vlr.gg/656824/semtex-vs-rejectz-challengers-2026-"
    "sea-split-2-rest-of-sea-qualifier-r3-1-1"
)
FORFEIT_URL = (
    "https://www.vlr.gg/656055/team-spica-vs-le-crapaud-challengers-"
    "2026-sea-split-2-indonesia-qualifier-r1"
)
LISTING_URL = "https://www.vlr.gg/event/matches/2976/some-event"


def _seed_pages(db_path):
    """Seed placeholder, forfeit and listing pages (no matches rows).

    Args:
        db_path: The tmp cache database path.

    Returns:
        Nothing.

    Raises:
        OSError: If a fixture file cannot be read.
    """
    for name, url in (
        (T2_PLACEHOLDER, PLACEHOLDER_URL),
        (T2_FORFEIT, FORFEIT_URL),
    ):
        html = (FIXTURES / name).read_text(encoding="utf-8")
        cache.set_cached_page(url, html, db_path)
    cache.set_cached_page(LISTING_URL, "<html></html>", db_path)


# Default mode ignores page-only entries and keeps new fields at 0.
def test_reparse_default_mode_ignores_page_only_entries(tmp_path):
    db_path = str(tmp_path / "cache.sqlite3")
    _seed_pages(db_path)
    summary = vlr.reparse_cached_matches(db_path)
    assert summary.reparsed == 0
    assert summary.missing_page == 0
    assert summary.failed == 0
    assert summary.failed_ids == ()
    assert summary.recovered == 0
    assert summary.unmatched_failed == 0
    assert summary.unmatched_failed_urls == ()
    assert summary.skipped_non_match == 0
    assert cache.list_cached_match_ids(db_path) == []


# Include mode recovers the placeholder, records the forfeit, skips the
# listing URL, and is idempotent on a second run.
def test_reparse_include_unmatched_recovers_and_is_idempotent(
    tmp_path,
):
    db_path = str(tmp_path / "cache.sqlite3")
    _seed_pages(db_path)
    summary = vlr.reparse_cached_matches(
        db_path,
        include_unmatched=True,
        tolerate_final_map_errors=True,
    )
    assert summary.recovered == 1
    assert summary.unmatched_failed == 1
    assert summary.unmatched_failed_urls == (FORFEIT_URL,)
    assert summary.skipped_non_match == 1
    assert summary.reparsed == 0
    assert summary.failed == 0
    recovered = cache.get_cached_match("656824", db_path)
    assert recovered is not None
    assert recovered.best_of == "Bo3"
    assert len(recovered.maps) == 2
    assert cache.get_cached_match("656055", db_path) is None

    second = vlr.reparse_cached_matches(
        db_path,
        include_unmatched=True,
        tolerate_final_map_errors=True,
    )
    assert second.recovered == 0
    assert second.reparsed == 1
    assert second.unmatched_failed == 1
    assert second.unmatched_failed_urls == (FORFEIT_URL,)


# --include-unmatched alone stays strict: the placeholder page fails.
def test_reparse_include_unmatched_without_tolerance_stays_strict(
    tmp_path,
):
    db_path = str(tmp_path / "cache.sqlite3")
    _seed_pages(db_path)
    summary = vlr.reparse_cached_matches(
        db_path, include_unmatched=True
    )
    assert summary.recovered == 0
    assert summary.unmatched_failed == 2
    assert summary.unmatched_failed_urls == tuple(
        sorted((PLACEHOLDER_URL, FORFEIT_URL))
    )
    assert cache.list_cached_match_ids(db_path) == []


# The existing-row loop also honours the opt-in tolerance: a cached
# placeholder row fails strict and is repaired with the flag.
def test_reparse_existing_row_honours_tolerance(tmp_path):
    db_path = str(tmp_path / "cache.sqlite3")
    html = (FIXTURES / T2_PLACEHOLDER).read_text(encoding="utf-8")
    cache.set_cached_page(PLACEHOLDER_URL, html, db_path)
    tolerated = vlr.parse_match(
        html,
        PLACEHOLDER_URL,
        tolerate_final_map_errors=True,
    )
    cache.set_cached_match(tolerated, db_path)

    strict = vlr.reparse_cached_matches(db_path)
    assert strict.reparsed == 0
    assert strict.failed == 1
    assert strict.failed_ids == ("656824",)

    opted = vlr.reparse_cached_matches(
        db_path, tolerate_final_map_errors=True
    )
    assert opted.reparsed == 1
    assert opted.failed == 0


# CLI: default mode reports nothing to do (exit 2); both flags recover
# the placeholder and exit 0 with the extended summary line.
def test_driver_include_unmatched_flag_recovers(tmp_path, caplog):
    db_path = str(tmp_path / "cache.sqlite3")
    _seed_pages(db_path)
    caplog.set_level(logging.INFO)
    assert reparse_cache.main(["--db-path", db_path]) == 2
    assert "recovered=" not in caplog.text
    caplog.clear()
    assert (
        reparse_cache.main(
            [
                "--db-path",
                db_path,
                "--include-unmatched",
                "--tolerate-final-map-errors",
            ]
        )
        == 0
    )
    assert "recovered=1" in caplog.text
    assert "unmatched_failed=1" in caplog.text
    assert "skipped_non_match=1" in caplog.text
    assert FORFEIT_URL in caplog.text


# CLI: --tolerate-final-map-errors alone repairs a cached placeholder
# row in the existing-row loop (exit 0 instead of exit 1).
def test_driver_tolerate_flag_repairs_existing_row(
    tmp_path, caplog
):
    db_path = str(tmp_path / "cache.sqlite3")
    html = (FIXTURES / T2_PLACEHOLDER).read_text(encoding="utf-8")
    cache.set_cached_page(PLACEHOLDER_URL, html, db_path)
    tolerated = vlr.parse_match(
        html,
        PLACEHOLDER_URL,
        tolerate_final_map_errors=True,
    )
    cache.set_cached_match(tolerated, db_path)
    assert reparse_cache.main(["--db-path", db_path]) == 1
    caplog.set_level(logging.INFO)
    caplog.clear()
    assert (
        reparse_cache.main(
            ["--db-path", db_path, "--tolerate-final-map-errors"]
        )
        == 0
    )
    assert "reparsed=1" in caplog.text


# CLI: unmatched failures are warned but never change the exit code.
def test_driver_unmatched_failure_keeps_exit_zero(
    tmp_path, caplog
):
    db_path = str(tmp_path / "cache.sqlite3")
    match1 = _strip_player_ids(_parse("https://www.vlr.gg/1/x"))
    cache.set_cached_page(match1.url, MATCH_HTML, db_path)
    cache.set_cached_match(match1, db_path)
    forfeit = (FIXTURES / T2_FORFEIT).read_text(encoding="utf-8")
    cache.set_cached_page(FORFEIT_URL, forfeit, db_path)
    caplog.set_level(logging.WARNING)
    assert (
        reparse_cache.main(
            ["--db-path", db_path, "--include-unmatched"]
        )
        == 0
    )
    assert "unmatched failed page urls" in caplog.text
    assert FORFEIT_URL in caplog.text
