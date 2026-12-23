"""Tests for the capped, resumable tier-2 scrape driver (M55b1 D3).

No network is touched: every test injects fakes for the vlr primitives
and uses a temporary SQLite cache database.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from drivers import scrape_tier2
from scraper import cache, vlr
from scraper.models import IllegalScoreError, Match, Team

BASE = vlr.BASE_URL


def _event(event_id, name="Event One", region="emea"):
    """Build one fake scope event.

    Args:
        event_id: Positive integer vlr.gg event id.
        name: Configured event name.
        region: Configured scope region.

    Returns:
        A ``SimpleNamespace`` carrying the four ScopeEvent fields.

    Raises:
        Nothing.
    """
    slug = f"event-{event_id}"
    return SimpleNamespace(
        id=event_id,
        name=name,
        region=region,
        url=(
            f"{BASE}/event/matches/{event_id}/{slug}/?series_id=all"
        ),
    )


def _config(tmp_path, events):
    """Build a fake Config with one ``tier2`` scope and tmp cache.

    Args:
        tmp_path: pytest temporary directory path.
        events: Sequence of fake scope events.

    Returns:
        A ``SimpleNamespace`` whose ``event_scopes['tier2']`` carries
        ``name``, ``cache_db`` (under ``tmp_path``) and ``events``.

    Raises:
        Nothing.
    """
    scope = SimpleNamespace(
        name="tier2",
        cache_db=tmp_path / "tier2.sqlite3",
        events=tuple(events),
    )
    return SimpleNamespace(event_scopes={"tier2": scope})


def _listing_html(hrefs=(), page_links=()):
    """Build a minimal event listing page HTML snippet.

    Args:
        hrefs: Relative match hrefs rendered as match cards.
        page_links: Extra ``href`` values rendered as plain links.

    Returns:
        An HTML string with one ``a.wf-module-item.match-item`` card
        per href and one plain ``a`` per page link.

    Raises:
        Nothing.
    """
    cards = "".join(
        f'<a class="wf-module-item match-item" href="{href}"></a>'
        for href in hrefs
    )
    links = "".join(f'<a href="{href}"></a>' for href in page_links)
    return f"<html><body>{cards}{links}</body></html>"


def _match_href(match_id):
    """Build the relative match href for one match id.

    Args:
        match_id: Numeric match id string.

    Returns:
        A relative vlr.gg match path.

    Raises:
        Nothing.
    """
    return f"/{match_id}/team-a-vs-team-b"


def _match(match_id, event_name="Event One", event_id=100):
    """Build a minimal completed Match object for cache/fakes.

    Args:
        match_id: Numeric match id string.
        event_name: Event name carried by the match.
        event_id: Event id carried by the match (or ``None``).

    Returns:
        A ``Match`` dataclass instance.

    Raises:
        Nothing.
    """
    return Match(
        match_id=match_id,
        url=f"{BASE}/{match_id}/team-a-vs-team-b",
        event_name=event_name,
        date=datetime(2026, 6, 1, 12, 0, 0),
        team1=Team(name="Team A", team_id="1"),
        team2=Team(name="Team B", team_id="2"),
        team1_score=2,
        team2_score=0,
        best_of="Bo3",
        status="completed",
        event_id=event_id,
    )


class _Fakes:
    """Recorded fakes for the vlr primitives used by scrape_tier2.

    Attributes:
        pages: Mapping of URL to HTML served by ``fetch_page``.
        matches: Mapping of match id to Match (or Exception) served by
            ``get_match``.
        page_calls: URLs passed to the fake ``fetch_page``.
        match_calls: URLs passed to the fake ``get_match``.
        sleep_calls: Delays passed to the fake ``_sleep``.
        robots_calls: Count of fake ``fetch_robots_parser`` calls.
        disallowed: URLs the fake ``assert_allowed`` rejects.
        checked: URLs passed to the fake ``assert_allowed``.
    """

    def __init__(self):
        """Initialise empty fake state.

        Args:
            Nothing.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.pages = {}
        self.matches = {}
        self.page_calls = []
        self.match_calls = []
        self.sleep_calls = []
        self.robots_calls = 0
        self.disallowed = set()
        self.checked = []
        self.on_match_call = None

    def install(self, monkeypatch):
        """Install every fake onto the vlr/scrape_tier2 modules.

        Args:
            monkeypatch: pytest monkeypatch fixture.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """

        def fake_robots():
            """Count and return a dummy robots parser."""
            self.robots_calls += 1
            return object()

        def fake_assert(url, rp=None):
            """Record the URL and reject configured disallowed URLs."""
            self.checked.append(url)
            if url in self.disallowed:
                raise vlr.VlrRobotsError(url)

        def fake_fetch_page(
            url, use_cache=True, force_refresh=False, *, db_path=None
        ):
            """Serve configured HTML or raise a fetch error."""
            self.page_calls.append(url)
            value = self.pages.get(url)
            if isinstance(value, Exception):
                raise value
            if value is None:
                raise vlr.VlrFetchError(f"no fake page for {url}")
            return value

        def fake_get_match(url, use_cache=True, *, db_path=None):
            """Serve a configured Match/exception or count-cache."""
            index = len(self.match_calls)
            self.match_calls.append(url)
            if self.on_match_call is not None:
                self.on_match_call(index, url)
            match_id = vlr.extract_match_id(url)
            value = self.matches.get(match_id)
            if isinstance(value, Exception):
                raise value
            if value is None:
                return _match(match_id)
            return value

        def fake_sleep(seconds):
            """Record the requested delay without sleeping."""
            self.sleep_calls.append(seconds)

        monkeypatch.setattr(vlr, "fetch_robots_parser", fake_robots)
        monkeypatch.setattr(vlr, "assert_allowed", fake_assert)
        monkeypatch.setattr(vlr, "fetch_page", fake_fetch_page)
        monkeypatch.setattr(vlr, "get_match", fake_get_match)
        monkeypatch.setattr(scrape_tier2, "_sleep", fake_sleep)
        monkeypatch.setattr(
            scrape_tier2,
            "_utcnow",
            lambda: datetime(
                2026,
                12,
                22,
                tzinfo=timezone.utc,  # noqa: UP017
            ),
        )


def _progress(path):
    """Read and parse a progress JSON file.

    Args:
        path: Path to the progress file.

    Returns:
        The parsed JSON object.

    Raises:
        OSError: If the file is missing.
        ValueError: If the JSON is invalid.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _run(tmp_path, cfg, extra_args=()):
    """Run scrape_tier2.main with tmp progress path.

    Args:
        tmp_path: pytest temporary directory path.
        cfg: Fake config object.
        extra_args: Extra CLI argument strings.

    Returns:
        A tuple ``(exit_code, progress_path)``.

    Raises:
        Nothing.
    """
    progress = tmp_path / "progress.json"
    code = scrape_tier2.main(
        ["--progress", str(progress), *extra_args], config=cfg
    )
    return code, progress


# A cached match is served with no HTTP request at all.
def test_cached_match_no_http(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(event.url, _listing_html([_match_href("1")]), db)
    cache.set_cached_match(_match("1"), db)
    code, progress = _run(tmp_path, cfg)
    assert code == 0
    assert fakes.page_calls == []
    assert fakes.match_calls == []
    data = _progress(progress)
    assert data["state"] == "complete"
    assert data["events"][0]["listing_cached"] is True
    assert data["events"][0]["cached"] == 1
    assert data["http_fetches"] == 0


# A cached page with no parsed match is parsed without HTTP.
def test_cached_page_parsed_without_http(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(event.url, _listing_html([_match_href("1")]), db)
    match_url = BASE + _match_href("1")
    cache.set_cached_page(match_url, "<html>cached</html>", db)
    code, progress = _run(tmp_path, cfg)
    assert code == 0
    assert fakes.page_calls == []
    assert fakes.match_calls == [match_url]
    entry = _progress(progress)["events"][0]
    assert entry["parsed_from_cache"] == 1
    assert entry["fetched"] == 0


# A cached listing is reused unless --refresh-listings is passed.
def test_cached_listing_reused_unless_refresh(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(event.url, _listing_html(), db)
    fakes.pages[event.url] = _listing_html([_match_href("1")])
    code, progress = _run(tmp_path, cfg)
    assert code == 0
    assert fakes.page_calls == []
    assert _progress(progress)["events"][0]["listing_cached"] is True
    cache.set_cached_match(_match("1"), db)
    code2 = scrape_tier2.main(
        [
            "--progress",
            str(tmp_path / "p2.json"),
            "--refresh-listings",
        ],
        config=cfg,
    )
    assert code2 == 0
    assert fakes.page_calls == [event.url]


# --refresh-listings forces an HTTP listing fetch even when cached.
def test_refresh_listings_fetches(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(event.url, _listing_html(), db)
    fakes.pages[event.url] = _listing_html([_match_href("1")])
    fakes.matches["1"] = _match("1")
    code, progress = _run(tmp_path, cfg, ["--refresh-listings"])
    assert code == 0
    assert fakes.page_calls == [event.url]
    data = _progress(progress)
    assert data["events"][0]["listing_cached"] is False
    assert data["http_fetches"] == 2


# Pagination links on the listing are followed in page order.
def test_pagination_pages_followed(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    page2 = "/event/matches/100/event-100/?series_id=all&page=2"
    page3 = "/event/matches/100/event-100/?series_id=all&page=3"
    cache.set_cached_page(
        event.url,
        _listing_html([_match_href("1")], [page3, page2, page2]),
        db,
    )
    cache.set_cached_page(
        BASE + page2, _listing_html([_match_href("2")]), db
    )
    fakes.pages[BASE + page3] = _listing_html([_match_href("3")])
    fakes.matches["1"] = _match("1")
    fakes.matches["2"] = _match("2")
    fakes.matches["3"] = _match("3")
    code, progress = _run(tmp_path, cfg)
    assert code == 0
    assert fakes.page_calls == [BASE + page3]
    entry = _progress(progress)["events"][0]
    assert entry["listing_pages"] == 3
    assert entry["listed"] == 3
    assert entry["fetched"] == 3


# The budget cap exits 6 with state capped and no request after the cap.
def test_budget_cap_exits_6_no_request_after(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(
        event.url,
        _listing_html([_match_href("1"), _match_href("2")]),
        db,
    )
    fakes.matches["1"] = _match("1")
    fakes.matches["2"] = _match("2")
    code, progress = _run(tmp_path, cfg, ["--max-fetches", "1"])
    assert code == 6
    assert fakes.match_calls == [BASE + _match_href("1")]
    data = _progress(progress)
    assert data["state"] == "capped"
    assert data["http_fetches"] == 1
    assert data["max_fetches"] == 1
    assert data["totals"]["fetched"] == 1


# Capping mid-event leaves later events as null-count entries.
def test_cap_marks_unreached_events_null(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    events = [_event(100), _event(101, name="Event Two")]
    cfg = _config(tmp_path, events)
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(
        event_url := events[0].url, _listing_html([_match_href("1")]),
        db,
    )
    fakes.matches["1"] = _match("1")
    code, progress = _run(tmp_path, cfg, ["--max-fetches", "0"])
    assert code == 6
    assert event_url == events[0].url
    data = _progress(progress)
    assert data["events"][0]["fetched"] == 0
    assert data["events"][0]["pending"] == 0
    assert data["events"][1]["listed"] is None
    assert data["events"][1]["fetched"] is None
    assert data["events"][1]["observed_event_names"] == []


# A block exits 5 immediately, makes no further request, state blocked.
def test_blocked_exits_5_no_further_request(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    events = [_event(100), _event(101, name="Event Two")]
    cfg = _config(tmp_path, events)
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(
        events[0].url,
        _listing_html([_match_href("1"), _match_href("2")]),
        db,
    )
    cache.set_cached_page(events[1].url, _listing_html(), db)
    fakes.matches["1"] = vlr.VlrBlockedError("403")
    code, progress = _run(tmp_path, cfg)
    assert code == 5
    assert fakes.match_calls == [BASE + _match_href("1")]
    data = _progress(progress)
    assert data["state"] == "blocked"
    assert data["http_fetches"] == 1
    assert data["events"][1]["listed"] is None


# A robots.txt fetch failure exits 2 with zero fetches.
def test_robots_failure_exits_2(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)

    def boom():
        """Raise a robots fetch failure."""
        raise vlr.VlrFetchError("robots down")

    monkeypatch.setattr(vlr, "fetch_robots_parser", boom)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    code, progress = _run(tmp_path, cfg)
    assert code == 2
    assert fakes.page_calls == []
    assert fakes.match_calls == []
    assert not progress.exists()


# A blocked robots.txt fetch exits 5.
def test_robots_blocked_exits_5(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)

    def boom():
        """Raise a block on the robots fetch."""
        raise vlr.VlrBlockedError("429")

    monkeypatch.setattr(vlr, "fetch_robots_parser", boom)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    code, _ = _run(tmp_path, cfg)
    assert code == 5
    assert fakes.page_calls == []


# A robots-disallowed match exits 3 and records its URL.
def test_disallowed_match_exits_3(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(event.url, _listing_html([_match_href("1")]), db)
    match_url = BASE + _match_href("1")
    fakes.disallowed.add(match_url)
    code, progress = _run(tmp_path, cfg)
    assert code == 3
    assert fakes.match_calls == []
    data = _progress(progress)
    assert data["state"] == "complete"
    assert data["events"][0]["disallowed"] == 1
    assert data["disallowed_urls"] == [match_url]


# A recoverable failure exits 1 and records the failed URL.
def test_recoverable_failure_exits_1(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(event.url, _listing_html([_match_href("1")]), db)
    match_url = BASE + _match_href("1")
    fakes.matches["1"] = vlr.VlrFetchError("network")
    code, progress = _run(tmp_path, cfg)
    assert code == 1
    data = _progress(progress)
    assert data["events"][0]["failed"] == 1
    assert data["failed_urls"] == [match_url]


# An illegal cached scoreline counts as failed.
def test_illegal_cached_score_counts_failed(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(event.url, _listing_html([_match_href("1")]), db)

    def raise_illegal(match_id, db_path=None):
        """Raise IllegalScoreError for the cached lookup."""
        raise IllegalScoreError("bad score")

    monkeypatch.setattr(cache, "get_cached_match", raise_illegal)
    code, progress = _run(tmp_path, cfg)
    assert code == 1
    assert _progress(progress)["events"][0]["failed"] == 1


# --listings-only fetches the listing but no match page.
def test_listings_only_fetches_no_match(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    fakes.pages[event.url] = _listing_html(
        [_match_href("1"), _match_href("2")]
    )
    cache.set_cached_match(_match("1"), db)
    code, progress = _run(tmp_path, cfg, ["--listings-only"])
    assert code == 0
    assert fakes.page_calls == [event.url]
    assert fakes.match_calls == []
    data = _progress(progress)
    assert data["state"] == "listings_only"
    entry = data["events"][0]
    assert entry["listed"] == 2
    assert entry["cached"] == 1
    assert entry["pending"] == 1


# --offline makes zero calls, robots.txt included.
def test_offline_zero_calls(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(
        event.url,
        _listing_html([_match_href("1"), _match_href("2")]),
        db,
    )
    cache.set_cached_match(_match("1"), db)
    code, progress = _run(tmp_path, cfg, ["--offline"])
    assert code == 0
    assert fakes.robots_calls == 0
    assert fakes.page_calls == []
    assert fakes.match_calls == []
    assert fakes.checked == []
    data = _progress(progress)
    assert data["state"] == "offline"
    assert data["events"][0]["cached"] == 1
    assert data["events"][0]["pending"] == 1


# Delay is slept between HTTP requests but not before the first.
def test_delay_between_requests_not_before_first(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(
        event.url,
        _listing_html([_match_href("1"), _match_href("2")]),
        db,
    )
    fakes.matches["1"] = _match("1")
    fakes.matches["2"] = _match("2")
    code, _ = _run(tmp_path, cfg, ["--delay", "2.0"])
    assert code == 0
    assert fakes.sleep_calls == [2.0]
    assert len(fakes.match_calls) == 2


# An uncached listing fetch also spaces out the following match fetch.
def test_delay_covers_listing_then_match(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    fakes.pages[event.url] = _listing_html([_match_href("1")])
    fakes.matches["1"] = _match("1")
    code, _ = _run(tmp_path, cfg, ["--delay", "1.5"])
    assert code == 0
    assert fakes.sleep_calls == [1.5]
    assert fakes.page_calls == [event.url]


# Unknown scope and foreign --event-id exit 4 before any fetch.
@pytest.mark.parametrize(
    "argv",
    [
        ["--scope", "nope"],
        ["--scope", "tier2", "--event-id", "999"],
    ],
)
def test_config_errors_exit_4(tmp_path, monkeypatch, argv):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    cfg = _config(tmp_path, [_event(100)])
    code = scrape_tier2.main(argv, config=cfg)
    assert code == 4
    assert fakes.robots_calls == 0
    assert fakes.page_calls == []


# Observed event names and ids are recorded sorted and unique.
def test_observed_event_names_and_ids(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100, name="Listing Name")
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(
        event.url,
        _listing_html(
            [_match_href("1"), _match_href("2"), _match_href("3")]
        ),
        db,
    )
    cache.set_cached_match(_match("1", "Real Name", 100), db)
    cache.set_cached_match(_match("2", "Other Name", 100), db)
    cache.set_cached_match(_match("3", "Real Name", 100), db)
    code, progress = _run(tmp_path, cfg)
    assert code == 0
    entry = _progress(progress)["events"][0]
    assert entry["observed_event_names"] == ["Other Name", "Real Name"]
    assert entry["observed_event_ids"] == [100]


# The progress file has the D3 shape and no temp file is left behind.
def test_progress_shape_and_atomic_write(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(event.url, _listing_html(), db)
    code, progress = _run(tmp_path, cfg)
    assert code == 0
    data = _progress(progress)
    assert set(data) == {
        "schema_version",
        "scope",
        "state",
        "started_at",
        "updated_at",
        "http_fetches",
        "max_fetches",
        "delay",
        "totals",
        "events",
        "failed_urls",
        "disallowed_urls",
    }
    assert data["schema_version"] == 1
    assert data["scope"] == "tier2"
    assert data["started_at"] == "2026-12-22T00:00:00"
    assert data["updated_at"] == "2026-12-22T00:00:00"
    assert set(data["totals"]) == {
        "events",
        "listed",
        "cached",
        "fetched",
        "parsed_from_cache",
        "pending",
        "failed",
        "disallowed",
        "unparseable_cards",
    }
    entry = data["events"][0]
    assert set(entry) == {
        "id",
        "name",
        "region",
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
        "observed_event_names",
        "observed_event_ids",
    }
    assert list(progress.parent.glob("*.tmp")) == []


# Unparseable listing cards are skipped and counted.
def test_unparseable_cards_counted(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(
        event.url,
        _listing_html(["/event/123/not-a-match", _match_href("1")]),
        db,
    )
    cache.set_cached_match(_match("1"), db)
    code, progress = _run(tmp_path, cfg)
    assert code == 0
    entry = _progress(progress)["events"][0]
    assert entry["unparseable_cards"] == 1
    assert entry["listed"] == 1


# Progress is rewritten every N HTTP fetches even mid-event.
def test_progress_written_every_25_fetches(
    tmp_path, monkeypatch
):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    monkeypatch.setattr(scrape_tier2, "_PROGRESS_EVERY_FETCHES", 2)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(
        event.url,
        _listing_html(
            [_match_href("1"), _match_href("2"), _match_href("3")]
        ),
        db,
    )
    progress_path = tmp_path / "progress.json"
    seen = {}

    def on_call(index, url):
        """Record whether progress existed before a fetch call."""
        seen[index] = progress_path.exists()

    fakes.on_match_call = on_call
    code = scrape_tier2.main(
        ["--progress", str(progress_path)], config=cfg
    )
    assert code == 0
    assert seen[0] is False
    assert seen[2] is True
    assert _progress(progress_path)["http_fetches"] == 3


# A second run resumes: cached matches are skipped, remainder fetched.
def test_resume_second_run_fetches_remainder(tmp_path, monkeypatch):
    fakes = _Fakes()
    fakes.install(monkeypatch)
    event = _event(100)
    cfg = _config(tmp_path, [event])
    db = cfg.event_scopes["tier2"].cache_db
    cache.set_cached_page(
        event.url,
        _listing_html([_match_href("1"), _match_href("2")]),
        db,
    )

    def fetch_and_cache(url, use_cache=True, *, db_path=None):
        """Parse-and-cache fake that stores the match in the DB."""
        match_id = vlr.extract_match_id(url)
        match = _match(match_id)
        cache.set_cached_match(match, db_path)
        return match

    monkeypatch.setattr(vlr, "get_match", fetch_and_cache)
    first_progress = tmp_path / "p1.json"
    fakes.match_calls = []
    code1 = scrape_tier2.main(
        [
            "--progress",
            str(first_progress),
            "--max-fetches",
            "1",
        ],
        config=cfg,
    )
    assert code1 == 6
    assert _progress(first_progress)["state"] == "capped"
    second_progress = tmp_path / "p2.json"
    calls = []

    def counting_get_match(url, use_cache=True, *, db_path=None):
        """Count the resumed run's match fetches."""
        calls.append(url)
        return fetch_and_cache(url, use_cache, db_path=db_path)

    monkeypatch.setattr(vlr, "get_match", counting_get_match)
    code2 = scrape_tier2.main(
        ["--progress", str(second_progress)], config=cfg
    )
    assert code2 == 0
    assert calls == [BASE + _match_href("2")]
    entry = _progress(second_progress)["events"][0]
    assert entry["cached"] == 1
    assert entry["fetched"] == 1
    assert _progress(second_progress)["state"] == "complete"


# parse_args validates max-fetches and delay bounds.
def test_parse_args_validation():
    # Defaults and explicit values parse as documented.
    args = scrape_tier2.parse_args([])
    assert args.scope == "tier2"
    assert args.max_fetches == 1000
    assert args.delay == 1.5
    assert args.output_dir == "data"
    assert args.progress is None
    assert args.refresh_listings is False
    assert args.listings_only is False
    assert args.offline is False
    args2 = scrape_tier2.parse_args(["--max-fetches", "0"])
    assert args2.max_fetches == 0
    assert scrape_tier2.parse_args(["--delay", "1.0"]).delay == 1.0


@pytest.mark.parametrize("flag", ["--max-fetches", "--delay"])
@pytest.mark.parametrize("value", ["-1", "abc", "nan"])
def test_parse_args_rejects_bad_values(flag, value):
    with pytest.raises(SystemExit):
        scrape_tier2.parse_args([flag, value])


# --delay below the 1.0 s polite floor is rejected.
def test_parse_args_rejects_fast_delay():
    with pytest.raises(SystemExit):
        scrape_tier2.parse_args(["--delay", "0.5"])
