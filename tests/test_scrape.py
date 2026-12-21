"""Tests for scrape (roadmap M7): the CLI driver over config + scraper.vlr.

No live network and no real config.json access: the driver's
dependencies (robots fetch, robots gate, event scraping, config.ACTIVE)
are all monkeypatched, mirroring the tests/test_config.py pattern of
testing a root-level module.
"""

import json
import logging
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pytest

from drivers import scrape
from scraper import vlr
from scraper.models import IllegalScoreError

# The two real configured event URLs (same values as config.json), used
# as the fake ACTIVE.event_urls so tests exercise realistic input.
EVENT_URLS = (
    "https://www.vlr.gg/event/matches/2976/vct-2026-emea-stage-2/?group=completed",
    "https://www.vlr.gg/event/matches/2863/vct-2026-emea-stage-1/?group=completed",
)
HISTORY_URLS = (
    (
        "https://www.vlr.gg/event/matches/1998/"
        "champions-tour-2024-emea-stage-1/?group=completed"
    ),
    (
        "https://www.vlr.gg/event/matches/2094/"
        "champions-tour-2024-emea-stage-2/?group=completed"
    ),
)


class _FakeEventUrls:
    """Minimal stand-in for ``config.ACTIVE`` exposing only ``event_urls``.

    Lets tests point the driver at a fixed URL list without touching
    the real ``config.json`` (and without the lazy ``config.ACTIVE``
    load firing at an unexpected moment).
    """

    def __init__(self, urls, history_urls=()):
        """Store the event URLs.

        Args:
            urls: Iterable of event URL strings, stored as a tuple.
            history_urls: Iterable of history event URL strings,
                stored as a tuple (default empty).

        Returns:
            Nothing; the constructor only stores state.
        """
        self.event_urls = tuple(urls)
        self.history_event_urls = tuple(history_urls)


class _FakeScraper:
    """Fake for ``vlr.get_matches_from_event`` that records calls and can fail.

    Stands in for the real function so tests never touch the network or
    the cache. Each call appends its ``(url, use_cache)`` tuple to the
    shared ``calls`` list and returns a one-element match list, unless
    ``url`` equals ``fail_url``, in which case ``fail_error`` is raised
    instead.
    """

    def __init__(self, calls, fail_url=None, fail_error=None):
        """Configure the fake.

        Args:
            calls: List to append ``(url, use_cache)`` tuples to.
            fail_url: The URL whose scrape should fail; ``None`` means
                never fail.
            fail_error: The exception instance raised when scraping
                ``fail_url``.

        Returns:
            Nothing; the constructor only stores state.
        """
        self.calls = calls
        self.fail_url = fail_url
        self.fail_error = fail_error

    def __call__(
        self,
        url,
        use_cache=True,
        robots_parser=None,
        robots_skipped=None,
        failed_matches=None,
    ):
        """Simulate ``vlr.get_matches_from_event``.

        Args:
            url: The event URL being scraped.
            use_cache: The cache flag forwarded by the driver.
            robots_parser: The robots parser forwarded by the driver
                (ignored by the fake; the real function uses it to gate
                individual match pages).
            robots_skipped: The list the real function appends
                robots-disallowed match URLs to (ignored by the fake;
                the fake never reports skips).
            failed_matches: The list the real function appends
                fetch/parse-failed match URLs to (ignored by the fake;
                the fake never reports failures).

        Returns:
            A one-element list of fake match objects for URLs other
            than ``fail_url``.

        Raises:
            The configured ``fail_error`` when ``url == fail_url``.
        """
        self.calls.append((url, use_cache))
        if url == self.fail_url:
            raise self.fail_error
        return ["match-0"]


def _permissive_robots() -> RobotFileParser:
    """Build a robots parser with no rules, i.e. every URL allowed.

    Args:
        Nothing.

    Returns:
        An empty :class:`RobotFileParser` whose ``can_fetch`` returns
        ``True`` for every URL (no matching rule -> default-allow), so
        the driver's real ``assert_allowed`` passes without network
        access.

    Raises:
        Nothing.
    """
    rp = RobotFileParser()
    rp.parse([])
    return rp


def _disallow_first(url, rp=None):
    """Robots-gate fake that disallows the first configured event URL.

    Args:
        url: The event URL being checked.
        rp: The robots parser (ignored).

    Returns:
        Nothing for URLs other than the first configured event URL.

    Raises:
        vlr.VlrRobotsError: For the first configured event URL, with
            the URL embedded in the message.
    """
    if url == EVENT_URLS[0]:
        raise vlr.VlrRobotsError(f"robots.txt disallows fetching {url}")


def _raise_robots_fetch_error():
    """Robots-fetch fake that always raises ``VlrFetchError``.

    Args:
        Nothing.

    Returns:
        Nothing; always raises instead.

    Raises:
        vlr.VlrFetchError: Always, simulating an unreachable robots.txt.
    """
    raise vlr.VlrFetchError("robots.txt unreachable")


def _raise_robots_blocked():
    """Robots-fetch fake that always raises ``VlrBlockedError``.

    Args:
        Nothing.

    Returns:
        Nothing; always raises instead.

    Raises:
        vlr.VlrBlockedError: Always, simulating an HTTP 403/429 or
            repeated-5xx block on the robots.txt request.
    """
    raise vlr.VlrBlockedError("HTTP 429 (stopping immediately, no retry)")


# --------------------------------------------------------------------------
# parse_args
# --------------------------------------------------------------------------


def test_parse_args_no_cache_flag():
    # Default is caching on; --no-cache flips it off.
    assert scrape.parse_args([]).no_cache is False
    assert scrape.parse_args(["--no-cache"]).no_cache is True


def test_parse_args_include_history_flag():
    # The history scrape is opt-in: off by default, on only with the
    # explicit flag, so the weekly refresh never touches 2024/25 URLs.
    assert scrape.parse_args([]).include_history is False
    assert scrape.parse_args(["--include-history"]).include_history is True


# --------------------------------------------------------------------------
# main — happy path
# --------------------------------------------------------------------------


def test_main_happy_path(monkeypatch, caplog):
    # Every configured event URL is scraped exactly once (plus one
    # up-front robots fetch), with caching on by default, and main
    # returns 0 with an all-ok summary.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _FakeScraper(calls)
    )
    assert scrape.main([]) == 0
    assert [url for url, _ in calls] == list(EVENT_URLS)
    assert all(use_cache for _, use_cache in calls)
    assert "2/2 events ok" in caplog.text
    assert "2 total matches" in caplog.text


def test_main_with_history_scrapes_combined_urls(monkeypatch, caplog):
    # --include-history appends config.history_event_urls to the event
    # list (order preserved, no duplicates) and scrapes every one.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(
        scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS, HISTORY_URLS)
    )
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _FakeScraper(calls)
    )
    assert scrape.main(["--include-history"]) == 0
    assert [url for url, _ in calls] == list(EVENT_URLS) + list(HISTORY_URLS)
    assert "4/4 events ok" in caplog.text


def test_main_default_never_touches_history(monkeypatch, caplog):
    # Without --include-history, the history URLs are never scraped —
    # the weekly refresh and CI cache stay exactly as today.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(
        scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS, HISTORY_URLS)
    )
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _FakeScraper(calls)
    )
    assert scrape.main([]) == 0
    assert [url for url, _ in calls] == list(EVENT_URLS)
    assert "2/2 events ok" in caplog.text


def test_main_history_dedupes_overlap(monkeypatch, caplog):
    # A URL present in both event_urls and history_event_urls is
    # scraped once, in its first (event_urls) position.
    caplog.set_level(logging.INFO)
    overlap = (EVENT_URLS[0],)
    monkeypatch.setattr(
        scrape.config,
        "ACTIVE",
        _FakeEventUrls(EVENT_URLS, overlap),
    )
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _FakeScraper(calls)
    )
    assert scrape.main(["--include-history"]) == 0
    assert [url for url, _ in calls] == list(EVENT_URLS)


# --------------------------------------------------------------------------
# main — per-event error isolation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fail_error", "message"),
    [
        (vlr.VlrFetchError("network down"), "network down"),
        (vlr.VlrParseError("missing .match-header"), "missing .match-header"),
        (IllegalScoreError("13-12 illegal"), "13-12 illegal"),
    ],
)
def test_main_event_failure_is_isolated(monkeypatch, caplog, fail_error, message):
    # One event's scrape raising any member of _RECOVERABLE_EXCEPTIONS
    # (a fetch error, a parse error, or an illegal-score error — the
    # tuple is the source of truth this parametrization mirrors) must
    # not abort the run: the remaining event is still processed, the
    # failure is logged, main returns 1 (retryable), and the summary
    # counts the disallowed list as empty so robots policy stops are
    # never conflated with genuine failures.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []
    fake = _FakeScraper(calls, fail_url=EVENT_URLS[0], fail_error=fail_error)
    monkeypatch.setattr(scrape.vlr, "get_matches_from_event", fake)
    assert scrape.main([]) == 1
    assert [url for url, _ in calls] == [EVENT_URLS[0], EVENT_URLS[1]]
    assert message in caplog.text
    assert "1/2 events ok" in caplog.text
    assert "0 disallowed by robots" in caplog.text


# --------------------------------------------------------------------------
# main — robots gate
# --------------------------------------------------------------------------


def test_main_robots_disallowed_skips_only_that_event(monkeypatch, caplog):
    # An event disallowed by robots.txt is skipped without being
    # scraped at all; the allowed event is still processed. Disallowed
    # events are tracked separately from genuine failures: the summary
    # says "0 failed" and main returns exit code 3 (a policy stop, not
    # a retryable bug — automation retrying on exit 1 must never retry
    # a disallowed URL).
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(scrape.vlr, "assert_allowed", _disallow_first)
    calls = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _FakeScraper(calls)
    )
    assert scrape.main([]) == 3
    assert [url for url, _ in calls] == [EVENT_URLS[1]]
    assert "robots.txt disallows" in caplog.text
    assert "1/2 events ok" in caplog.text
    assert "0 failed" in caplog.text
    assert "1 disallowed by robots" in caplog.text


def test_main_robots_fetch_failure_aborts_before_any_event(monkeypatch, caplog):
    # If robots.txt itself cannot be fetched, the whole run aborts
    # before any event URL is even checked: get_matches_from_event is
    # never called and main returns 2.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _raise_robots_fetch_error)
    calls = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _FakeScraper(calls)
    )
    assert scrape.main([]) == 2
    assert calls == []
    assert "could not fetch robots.txt" in caplog.text


# --------------------------------------------------------------------------
# main — cache flag forwarding
# --------------------------------------------------------------------------


def test_main_no_cache_forwards_use_cache_false(monkeypatch, caplog):
    # --no-cache must reach get_matches_from_event as use_cache=False
    # for every event URL.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _FakeScraper(calls)
    )
    assert scrape.main(["--no-cache"]) == 0
    assert calls == [(EVENT_URLS[0], False), (EVENT_URLS[1], False)]


def test_build_summary_single_format_across_branches():
    # Round-4 review finding regression: all summary branches must share
    # one builder so the wording cannot drift (the disallowed-only
    # branch used to hard-code "0 failed" with different formatting from
    # the failed branch's list-based builder). The builder is the single
    # source of truth for every summary line main() emits. The last
    # assertion also locks the round-5 per-match robots-skip clause: a
    # count only, since the per-URL warnings are already logged one per
    # skip by get_matches_from_event.
    assert (
        scrape._build_summary(2, 3, [], [], 98)
        == "2/3 events ok; 98 total matches"
    )
    assert (
        scrape._build_summary(2, 3, ["http://e1"], [], 98)
        == "2/3 events ok; 1 failed (http://e1); 0 disallowed by robots; "
        "98 total matches"
    )
    assert (
        scrape._build_summary(2, 3, [], ["http://e2"], 98)
        == "2/3 events ok; 0 failed; 1 disallowed by robots (http://e2); "
        "98 total matches"
    )
    assert (
        scrape._build_summary(2, 3, [], [], 98, ["http://m1", "http://m2"])
        == "2/3 events ok; 2 match pages disallowed by robots; "
        "98 total matches"
    )
    # Round-6 finding 1: per-match fetch/parse failures get their own
    # count-only clause (mirroring the robots-skip clause), so an event
    # whose matches all failed is not silently miscounted as ok.
    assert (
        scrape._build_summary(2, 3, [], [], 98, [], ["http://m1", "http://m2"])
        == "2/3 events ok; 2 match pages failed to fetch/parse; "
        "98 total matches"
    )


def test_main_match_level_robots_skips_surface_in_summary_and_exit_code(
    monkeypatch, caplog
):
    # Round-5 finding 1: per-match robots skips inside
    # get_matches_from_event used to be invisible to the driver — an
    # event whose match pages were all disallowed by robots still
    # counted as ok and the run exited 0 reporting success with zero
    # data. The driver must collect the skipped URLs and fold them into
    # the disallowed accounting: the summary names them (count only)
    # and the run exits 3 — the same policy-stop code as a whole-event
    # disallow — never 0.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []

    def fake_scraper(
        url,
        use_cache=True,
        robots_parser=None,
        robots_skipped=None,
        failed_matches=None,
    ):
        calls.append((url, use_cache))
        if robots_skipped is not None:
            robots_skipped.append("https://www.vlr.gg/12345/blocked-match")
        return ["match-0"]

    monkeypatch.setattr(scrape.vlr, "get_matches_from_event", fake_scraper)
    assert scrape.main([]) == 3
    assert [url for url, _ in calls] == list(EVENT_URLS)
    assert "2/2 events ok" in caplog.text
    # One skip per event -> 2 match pages total.
    assert "2 match pages disallowed by robots" in caplog.text


def test_main_match_skips_with_failure_still_returns_1(monkeypatch, caplog):
    # Exit-code priority is unchanged when both signals occur: genuine
    # failures (exit 1, retryable) outrank robots policy stops (exit 3),
    # matching the module docstring's documented priority — but the
    # match-skip clause still appears in the summary so the policy
    # signal is not lost inside the failure branch.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []

    def fake_scraper(
        url,
        use_cache=True,
        robots_parser=None,
        robots_skipped=None,
        failed_matches=None,
    ):
        calls.append((url, use_cache))
        if url == EVENT_URLS[0]:
            raise vlr.VlrFetchError("network down")
        if robots_skipped is not None:
            robots_skipped.append("https://www.vlr.gg/12345/blocked-match")
        return ["match-0"]

    monkeypatch.setattr(scrape.vlr, "get_matches_from_event", fake_scraper)
    assert scrape.main([]) == 1
    assert "1 match page disallowed by robots" in caplog.text
    assert "network down" in caplog.text


def test_main_match_fetch_failures_surface_in_summary_and_exit_code(
    monkeypatch, caplog
):
    # Round-6 finding 1: per-match fetch/parse failures inside
    # get_matches_from_event used to be invisible to the driver — an
    # event whose matches all failed still counted as ok and the run
    # exited 0 with zero data. The driver must collect the failed URLs
    # via failed_matches and fold them into the failure accounting: the
    # summary names them (count only) and the run exits 1 — the same
    # retryable code as an event-level failure — never 0.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []

    def fake_scraper(
        url,
        use_cache=True,
        robots_parser=None,
        robots_skipped=None,
        failed_matches=None,
    ):
        calls.append((url, use_cache))
        if failed_matches is not None:
            failed_matches.append("https://www.vlr.gg/12345/broken-match")
        return []

    monkeypatch.setattr(scrape.vlr, "get_matches_from_event", fake_scraper)
    assert scrape.main([]) == 1
    assert [url for url, _ in calls] == list(EVENT_URLS)
    assert "2/2 events ok" in caplog.text
    # One failure per event -> 2 match pages total.
    assert "2 match pages failed to fetch/parse" in caplog.text


# --------------------------------------------------------------------------
# _RECOVERABLE_EXCEPTIONS — single source of truth
# --------------------------------------------------------------------------


def test_recoverable_exceptions_single_source_of_truth():
    # Round-3 review finding regression: scrape.py must not maintain
    # its own copy of the recoverable-exception set — the per-event
    # isolation in scrape.main and the per-match isolation in
    # vlr.get_matches_from_event share one tuple
    # (vlr.RECOVERABLE_EXCEPTIONS), so adding a recoverable exception
    # type in one place can never silently leave the other layer
    # swallowing a different set. (Fails on the pre-fix code, which
    # hard-coded a second copy here.)
    assert scrape._RECOVERABLE_EXCEPTIONS is vlr.RECOVERABLE_EXCEPTIONS
    assert set(scrape._RECOVERABLE_EXCEPTIONS) == {
        vlr.VlrFetchError,
        vlr.VlrParseError,
        IllegalScoreError,
    }


# --------------------------------------------------------------------------
# scope mode, --event-id and --delay (M47.1a)
# --------------------------------------------------------------------------


class _ScopedConfig:
    """Fake ``config.ACTIVE`` carrying ``event_scopes`` for scope tests.

    Also exposes ``event_urls``/``history_event_urls`` so a test can
    assert default mode never reads the scope mapping.
    """

    def __init__(self, scopes, urls=EVENT_URLS, history_urls=()):
        """Store the fake config state.

        Args:
            scopes: Mapping of scope name to an EventScope-like object.
            urls: Tuple of default event URLs.
            history_urls: Tuple of history event URLs.

        Returns:
            Nothing; stores the attributes.

        Raises:
            Nothing.
        """
        self.event_scopes = scopes
        self.event_urls = tuple(urls)
        self.history_event_urls = tuple(history_urls)


class _RecordingScraper:
    """Fake ``get_matches_from_event`` recording every keyword argument."""

    def __init__(self, records, fail_url=None, fail_error=None):
        """Configure the recorder.

        Args:
            records: List to append one record dict to per call.
            fail_url: URL whose call raises ``fail_error``; None never.
            fail_error: Exception instance raised for ``fail_url``.

        Returns:
            Nothing; stores the state.

        Raises:
            Nothing.
        """
        self.records = records
        self.fail_url = fail_url
        self.fail_error = fail_error

    def __call__(self, url, **kwargs):
        """Record one call and optionally raise a configured error.

        Args:
            url: The event URL passed by the driver.
            kwargs: Every keyword argument the driver forwarded.

        Returns:
            A one-element list of fake matches.

        Raises:
            The configured ``fail_error`` when ``url == fail_url``.
        """
        self.records.append({"url": url, **kwargs})
        if url == self.fail_url:
            raise self.fail_error
        return ["match-0"]


def _scope_fixture():
    """Build a small real EventScope with two events for scrape tests.

    Returns:
        A :class:`utils.config.EventScope` named ``world2026``.

    Raises:
        Nothing.
    """
    from utils.config import EventScope, ScopeEvent

    events = (
        ScopeEvent(
            id=2863,
            name="VCT 2026: EMEA Stage 1",
            region="emea",
            url=EVENT_URLS[1],
        ),
        ScopeEvent(
            id=2976,
            name="VCT 2026: EMEA Stage 2",
            region="emea",
            url=EVENT_URLS[0],
        ),
    )
    return EventScope(
        name="world2026", cache_db=Path("/tmp/scope-test.sqlite3"),
        events=events,
    )


def test_parse_args_scope_and_event_id_defaults():
    # Scope is off by default and event_ids is an empty list.
    args = scrape.parse_args([])
    assert args.scope is None
    assert args.event_ids == []


def test_parse_args_event_id_requires_scope():
    # --event-id without --scope is an argument error.
    with pytest.raises(SystemExit):
        scrape.parse_args(["--event-id", "2863"])


def test_parse_args_scope_and_history_mutually_exclusive():
    # Scope mode and --include-history cannot be combined.
    with pytest.raises(SystemExit):
        scrape.parse_args(["--scope", "world2026", "--include-history"])


def test_parse_args_delay_default_and_minimum():
    # --delay defaults to POLITE_DELAY_SECONDS and rejects < 1.0.
    assert scrape.parse_args([]).delay == vlr.POLITE_DELAY_SECONDS
    assert scrape.parse_args(["--delay", "3"]).delay == 3.0
    with pytest.raises(SystemExit):
        scrape.parse_args(["--delay", "0.5"])


def test_main_scope_scrapes_scope_urls_with_db_path(monkeypatch, caplog):
    # Scope mode scrapes exactly the scope URLs in config order and
    # forwards db_path and delay_seconds to every call.
    caplog.set_level(logging.INFO)
    scope = _scope_fixture()
    fake_cfg = _ScopedConfig({"world2026": scope})
    monkeypatch.setattr(scrape.config, "ACTIVE", fake_cfg)
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(scrape, "_sleep", lambda _: None)
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    assert scrape.main(["--scope", "world2026", "--delay", "3"]) == 0
    assert [r["url"] for r in records] == list(scope.event_urls())
    assert all(r["db_path"] == scope.cache_db for r in records)
    assert all(r["delay_seconds"] == 3.0 for r in records)
    assert "2/2 events ok" in caplog.text


def test_main_scope_event_id_filters(monkeypatch, caplog):
    # --event-id restricts the scope to the requested event(s), keeping
    # scope order.
    caplog.set_level(logging.INFO)
    scope = _scope_fixture()
    fake_cfg = _ScopedConfig({"world2026": scope})
    monkeypatch.setattr(scrape.config, "ACTIVE", fake_cfg)
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(scrape, "_sleep", lambda _: None)
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    assert scrape.main(
        ["--scope", "world2026", "--event-id", "2863", "--delay", "2"]
    ) == 0
    assert [r["url"] for r in records] == [EVENT_URLS[1]]
    assert "1/1 events ok" in caplog.text


def test_main_unknown_scope_returns_4(monkeypatch, caplog):
    # An unknown --scope is a configuration error (exit 4) and nothing
    # is fetched, not even robots.txt.
    caplog.set_level(logging.INFO)
    fake_cfg = _ScopedConfig({"world2026": _scope_fixture()})
    monkeypatch.setattr(scrape.config, "ACTIVE", fake_cfg)
    called = []
    monkeypatch.setattr(
        scrape.vlr,
        "fetch_robots_parser",
        lambda: called.append("robots"),
    )
    assert scrape.main(["--scope", "nope"]) == 4
    assert called == []
    assert "unknown --scope" in caplog.text
    assert "world2026" in caplog.text


def test_main_unknown_event_id_returns_4(monkeypatch, caplog):
    # An --event-id outside the scope is a configuration error (exit 4)
    # and nothing is fetched.
    caplog.set_level(logging.INFO)
    fake_cfg = _ScopedConfig({"world2026": _scope_fixture()})
    monkeypatch.setattr(scrape.config, "ACTIVE", fake_cfg)
    called = []
    monkeypatch.setattr(
        scrape.vlr,
        "fetch_robots_parser",
        lambda: called.append("robots"),
    )
    assert scrape.main(
        ["--scope", "world2026", "--event-id", "9999"]
    ) == 4
    assert called == []
    assert "not in scope" in caplog.text


def test_main_default_mode_never_forwards_db_path(monkeypatch, caplog):
    # Default mode forwards exactly today's keywords: no db_path, no
    # delay_seconds when --delay is not passed.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    assert scrape.main([]) == 0
    assert len(records) == 2
    for record in records:
        assert "db_path" not in record
        assert "delay_seconds" not in record


def test_main_blocked_status_stops_immediately(monkeypatch, caplog):
    # A VlrBlockedError (HTTP 403/429 or repeated 5xx) stops the event
    # loop at once: the second event is never requested, the summary is
    # still logged, and exit is 5 (do not retry) rather than 1
    # (retryable).
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    records = []
    fake = _RecordingScraper(
        records,
        fail_url=EVENT_URLS[0],
        fail_error=vlr.VlrBlockedError("HTTP 403 (stopping immediately)"),
    )
    monkeypatch.setattr(scrape.vlr, "get_matches_from_event", fake)
    assert scrape.main([]) == 5
    assert [r["url"] for r in records] == [EVENT_URLS[0]]
    assert "stopping immediately" in caplog.text
    assert "do not retry" in caplog.text
    assert "summary: 0/2 events ok" in caplog.text


def test_main_blocked_after_progress_logs_summary_and_returns_5(
    monkeypatch, caplog
):
    # A block on the second event keeps the first event's progress in
    # the summary, and the remaining events are never requested.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    records = []
    fake = _RecordingScraper(
        records,
        fail_url=EVENT_URLS[1],
        fail_error=vlr.VlrBlockedError("HTTP 429 (stopping immediately)"),
    )
    monkeypatch.setattr(scrape.vlr, "get_matches_from_event", fake)
    assert scrape.main([]) == 5
    assert [r["url"] for r in records] == list(EVENT_URLS)
    assert "1/2 events ok" in caplog.text
    assert "1 total matches" in caplog.text


def test_main_robots_block_returns_5_and_scrapes_nothing(
    monkeypatch, caplog
):
    # A 403/429 on the robots.txt request itself stops the run before
    # any event is touched and returns exit 5 (blocked, do not retry).
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _FakeEventUrls(EVENT_URLS))
    monkeypatch.setattr(
        scrape.vlr, "fetch_robots_parser", _raise_robots_blocked
    )
    calls = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _FakeScraper(calls)
    )
    assert scrape.main([]) == 5
    assert calls == []
    assert "stopping immediately" in caplog.text
    assert "nothing scraped" in caplog.text


# --------------------------------------------------------------------------
# tracked-events mode (P36)
# --------------------------------------------------------------------------


def _tracked_event(event_id, slug, *, region="emea", status="completed"):
    """Build one registry event dict for tracked-mode tests.

    Args:
        event_id: The numeric event id.
        slug: The event URL slug.
        region: The event region.
        status: The event status string or ``None``.

    Returns:
        A registry event JSON object.

    Raises:
        Nothing.
    """
    return {
        "id": event_id,
        "slug": slug,
        "name": f"Event {event_id}",
        "region": region,
        "kind": "regional",
        "season": 2077,
        "status": status,
        "source": "discovered",
    }


def _write_tracked_fixtures(tmp_path, events):
    """Write a tmp policy copy and a tmp registry with ``events``.

    Args:
        tmp_path: The pytest temporary directory.
        events: Sequence of registry event dicts, written in order.

    Returns:
        A ``(policy_path, registry_path)`` tuple.

    Raises:
        Nothing expected; propagates file-write errors.
    """
    policy_src = Path(__file__).resolve().parents[1] / "event_discovery.json"
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        policy_src.read_text(encoding="utf-8"), encoding="utf-8"
    )
    registry_path = tmp_path / "tracked.json"
    registry_path.write_text(
        json.dumps({"schema_version": 1, "events": list(events)}),
        encoding="utf-8",
    )
    return policy_path, registry_path


def test_main_tracked_events_scrapes_expected_urls_in_order(
    monkeypatch, caplog, tmp_path
):
    # Tracked mode scrapes exactly the completed URLs of the v1-selected
    # events, preserving registry order.
    caplog.set_level(logging.INFO)
    policy_path, registry_path = _write_tracked_fixtures(
        tmp_path,
        [
            _tracked_event(103, "vct-2077-emea-second"),
            _tracked_event(104, "vct-2077-intl", region="international"),
            _tracked_event(101, "vct-2077-emea-first"),
            _tracked_event(102, "vct-2077-emea-upcoming", status="upcoming"),
        ],
    )
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    calls = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _FakeScraper(calls)
    )
    code = scrape.main(
        [
            "--tracked-events",
            str(registry_path),
            "--tracked-version",
            "v1",
            "--event-policy",
            str(policy_path),
        ]
    )
    assert code == 0
    expected = [
        (
            "https://www.vlr.gg/event/matches/103/"
            "vct-2077-emea-second/?group=completed"
        ),
        (
            "https://www.vlr.gg/event/matches/101/"
            "vct-2077-emea-first/?group=completed"
        ),
    ]
    assert [url for url, _ in calls] == expected
    assert "2/2 events ok" in caplog.text


def test_main_tracked_events_empty_selection_warns_and_returns_0(
    monkeypatch, caplog, tmp_path
):
    # A v1 selection with no completed URLs logs a warning, returns 0
    # and never fetches robots.txt or any event.
    caplog.set_level(logging.INFO)
    policy_path, registry_path = _write_tracked_fixtures(
        tmp_path,
        [_tracked_event(102, "vct-2077-emea-upcoming", status="upcoming")],
    )
    called = []
    monkeypatch.setattr(
        scrape.vlr,
        "fetch_robots_parser",
        lambda: called.append("robots"),
    )
    code = scrape.main(
        [
            "--tracked-events",
            str(registry_path),
            "--tracked-version",
            "v1",
            "--event-policy",
            str(policy_path),
        ]
    )
    assert code == 0
    assert called == []
    assert "no tracked events to scrape" in caplog.text


def test_main_tracked_events_invalid_registry_returns_2_before_http(
    monkeypatch, caplog, tmp_path
):
    # An invalid registry returns 2 before any HTTP, not even robots.txt.
    caplog.set_level(logging.INFO)
    policy_src = Path(__file__).resolve().parents[1] / "event_discovery.json"
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        policy_src.read_text(encoding="utf-8"), encoding="utf-8"
    )
    registry_path = tmp_path / "bad.json"
    registry_path.write_text("{not json", encoding="utf-8")
    called = []
    monkeypatch.setattr(
        scrape.vlr,
        "fetch_robots_parser",
        lambda: called.append("robots"),
    )
    code = scrape.main(
        [
            "--tracked-events",
            str(registry_path),
            "--tracked-version",
            "v1",
            "--event-policy",
            str(policy_path),
        ]
    )
    assert code == 2
    assert called == []
    assert "registry" in caplog.text


@pytest.mark.parametrize(
    "argv",
    [
        ["--tracked-events", "reg.json"],
        ["--tracked-version", "v1"],
        [
            "--tracked-events", "reg.json",
            "--tracked-version", "v1",
            "--scope", "world2026",
        ],
        [
            "--tracked-events", "reg.json",
            "--tracked-version", "v1",
            "--include-history",
        ],
    ],
)
def test_parse_args_tracked_events_flag_conflicts(argv):
    # Missing partner or conflicting flags are argument errors.
    with pytest.raises(SystemExit):
        scrape.parse_args(argv)


# --------------------------------------------------------------------------
# registry-extended scope mode and inter-event delay (P37)
# --------------------------------------------------------------------------


def _world_config():
    """Build a fake ACTIVE config carrying the committed world scope.

    Args:
        Nothing.

    Returns:
        A :class:`_ScopedConfig` with the committed config's scopes.

    Raises:
        Nothing expected; propagates config loading errors.
    """
    cfg = scrape.config.load_config()
    return _ScopedConfig(cfg.event_scopes)


def _registry_with_status(tmp_path, event_id, status):
    """Write a tmp registry copy with one event's status changed.

    Args:
        tmp_path: The pytest temporary directory.
        event_id: The event id whose status is changed.
        status: The new status string.

    Returns:
        The path of the written tmp registry file.

    Raises:
        Nothing expected; propagates file-write errors.
    """
    src = Path(__file__).resolve().parents[1] / "tracked_events.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    for event in data["events"]:
        if event["id"] == event_id:
            event["status"] = status
    path = tmp_path / "tracked.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _write_registry_status(tmp_path, name, event_id, status):
    """Write a named tmp registry copy with one event's status changed.

    Args:
        tmp_path: The pytest temporary directory.
        name: The output filename under ``tmp_path``.
        event_id: The event id whose status is changed.
        status: The new status string.

    Returns:
        The path of the written tmp registry file.

    Raises:
        Nothing expected; propagates file-write errors.
    """
    src = Path(__file__).resolve().parents[1] / "tracked_events.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    for event in data["events"]:
        if event["id"] == event_id:
            event["status"] = status
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_main_scope_world_scrapes_seed_events_only(monkeypatch, caplog):
    # --scope world scrapes the 11 seed URLs with refresh_listing=False
    # and skips the upcoming 2027 registry events.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _world_config())
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(scrape, "_sleep", lambda _: None)
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    assert scrape.main(["--scope", "world", "--delay", "3"]) == 0
    scope = scrape.config.load_config().event_scopes["world"]
    assert [r["url"] for r in records] == list(scope.event_urls())
    assert all(r["refresh_listing"] is False for r in records)
    assert len(records) == 11
    assert all("3176" not in r["url"] for r in records)


def test_main_scope_world_appends_ongoing_registry_event(
    monkeypatch, caplog, tmp_path
):
    # An ongoing 2027 registry event is appended after the seed with
    # refresh_listing=True.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _world_config())
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(scrape, "_sleep", lambda _: None)
    registry_path = _registry_with_status(tmp_path, 3176, "ongoing")
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    code = scrape.main(
        [
            "--scope", "world",
            "--tracked-events", str(registry_path),
            "--delay", "3",
        ]
    )
    assert code == 0
    scope = scrape.config.load_config().event_scopes["world"]
    urls = [r["url"] for r in records]
    assert urls[:11] == list(scope.event_urls())
    assert urls[11] == (
        "https://www.vlr.gg/event/matches/3176/"
        "vct-2027-emea-kickoff/?group=completed"
    )
    assert all(r["refresh_listing"] is False for r in records[:11])
    assert records[11]["refresh_listing"] is True


def test_main_scope_sleeps_between_consecutive_events(
    monkeypatch, caplog
):
    # In scope mode _sleep is called n_events - 1 times with --delay.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _world_config())
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    sleeps = []
    monkeypatch.setattr(scrape, "_sleep", sleeps.append)
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    assert scrape.main(["--scope", "world", "--delay", "3"]) == 0
    assert len(records) == 11
    assert sleeps == [3.0] * 10


def test_main_scope_world_invalid_registry_returns_2_before_http(
    monkeypatch, caplog, tmp_path
):
    # An invalid registry returns 2 before robots.txt is fetched.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _world_config())
    called = []
    monkeypatch.setattr(
        scrape.vlr,
        "fetch_robots_parser",
        lambda: called.append("robots"),
    )
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    code = scrape.main(
        ["--scope", "world", "--tracked-events", str(bad)]
    )
    assert code == 2
    assert called == []
    assert "invalid event registry" in caplog.text


def test_main_scope_without_registry_flag_with_tracked_events_returns_4(
    monkeypatch, caplog, tmp_path
):
    # --tracked-events with a name-only scope is a configuration error
    # (exit 4) before any robots fetch.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(
        scrape.config,
        "ACTIVE",
        _ScopedConfig({"world2026": _scope_fixture()}),
    )
    called = []
    monkeypatch.setattr(
        scrape.vlr,
        "fetch_robots_parser",
        lambda: called.append("robots"),
    )
    code = scrape.main(
        [
            "--scope", "world2026",
            "--tracked-events", str(tmp_path / "tracked.json"),
        ]
    )
    assert code == 4
    assert called == []
    assert "tracked_events_version" in caplog.text


def test_main_scope_world2026_kwargs_unchanged(monkeypatch):
    # world2026 keeps today's kwargs: no refresh_listing key is passed,
    # so the default applies.
    monkeypatch.setattr(
        scrape.config,
        "ACTIVE",
        _ScopedConfig({"world2026": _scope_fixture()}),
    )
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(scrape, "_sleep", lambda _: None)
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    assert scrape.main(["--scope", "world2026"]) == 0
    assert all("refresh_listing" not in r for r in records)


def test_parse_args_cached_completed_listings_flag():
    # The P42 snapshot path is None by default and set only when passed.
    assert scrape.parse_args([]).cached_completed_listings is None
    assert (
        scrape.parse_args(
            ["--cached-completed-listings", "snapshot.json"]
        ).cached_completed_listings
        == "snapshot.json"
    )


def test_cached_completed_listings_only_affects_completed_registry_member(
    monkeypatch, caplog, tmp_path
):
    # With the snapshot, a completed registry member gets
    # refresh_listing=False while an ongoing member stays True; without
    # the flag the completed member keeps its True.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _world_config())
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(scrape, "_sleep", lambda _: None)
    registry_path = _registry_with_status(tmp_path, 3176, "completed")
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    for event in data["events"]:
        if event["id"] == 3178:
            event["status"] = "ongoing"
    registry_path.write_text(json.dumps(data), encoding="utf-8")
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    assert scrape.main(
        [
            "--scope", "world",
            "--tracked-events", str(registry_path),
            "--cached-completed-listings", str(registry_path),
        ]
    ) == 0
    by_url = {r["url"]: r for r in records}
    completed_url = (
        "https://www.vlr.gg/event/matches/3176/"
        "vct-2027-emea-kickoff/?group=completed"
    )
    ongoing_url = (
        "https://www.vlr.gg/event/matches/3178/"
        "vct-2027-americas-kickoff/?group=completed"
    )
    assert by_url[completed_url]["refresh_listing"] is False
    assert by_url[ongoing_url]["refresh_listing"] is True
    records.clear()
    assert scrape.main(
        [
            "--scope", "world",
            "--tracked-events", str(registry_path),
        ]
    ) == 0
    by_url = {r["url"]: r for r in records}
    assert by_url[completed_url]["refresh_listing"] is True


def test_completed_snapshot_flip_refreshes_listing_once(
    monkeypatch, caplog, tmp_path
):
    # An event ongoing in the pre-discovery snapshot but completed in
    # the current registry must refresh its cached listing (the cached
    # one predates the final result).
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(scrape.config, "ACTIVE", _world_config())
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(scrape, "_sleep", lambda _: None)
    snapshot = _write_registry_status(
        tmp_path, "snapshot.json", 3176, "ongoing"
    )
    current = _write_registry_status(
        tmp_path, "current.json", 3176, "completed"
    )
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    assert scrape.main(
        [
            "--scope", "world",
            "--tracked-events", str(current),
            "--cached-completed-listings", str(snapshot),
        ]
    ) == 0
    by_url = {r["url"]: r for r in records}
    completed_url = (
        "https://www.vlr.gg/event/matches/3176/"
        "vct-2027-emea-kickoff/?group=completed"
    )
    assert by_url[completed_url]["refresh_listing"] is True


@pytest.mark.parametrize("kind", ["missing", "invalid"])
def test_cached_completed_listings_bad_snapshot_refreshes_all(
    monkeypatch, caplog, tmp_path, kind
):
    # A missing or invalid snapshot fails safe: no completed listing is
    # treated as cached and the current completed event refreshes.
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(scrape.config, "ACTIVE", _world_config())
    monkeypatch.setattr(scrape.vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(scrape, "_sleep", lambda _: None)
    current = _write_registry_status(
        tmp_path, "current.json", 3176, "completed"
    )
    snapshot = tmp_path / "snapshot.json"
    if kind == "invalid":
        snapshot.write_text("{not json", encoding="utf-8")
    records = []
    monkeypatch.setattr(
        scrape.vlr, "get_matches_from_event", _RecordingScraper(records)
    )
    assert scrape.main(
        [
            "--scope", "world",
            "--tracked-events", str(current),
            "--cached-completed-listings", str(snapshot),
        ]
    ) == 0
    by_url = {r["url"]: r for r in records}
    completed_url = (
        "https://www.vlr.gg/event/matches/3176/"
        "vct-2027-emea-kickoff/?group=completed"
    )
    assert by_url[completed_url]["refresh_listing"] is True
    assert "ignoring --cached-completed-listings snapshot" in caplog.text
