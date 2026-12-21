"""Offline request-count simulation for P42 incremental fetching (V10).

No network: a fake ``fetch_page`` counts calls by URL kind (robots,
listing, match) and serves the saved D15 listing fixture plus the
saved upcoming match page. A temporary SQLite DB holds the
``upcoming_state`` table, and an injected clock drives the D16
freshness boundaries.
"""

from datetime import datetime, timedelta
from pathlib import Path
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup

from drivers.scrape_fixtures import write_fixtures_file, write_tbd_file
from scraper import cache, vlr
from scraper.upcoming import get_upcoming_fixtures

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
LISTING_URL = (
    "https://www.vlr.gg/event/matches/3181/"
    "vct-2027-pacific-kickoff/?group=upcoming"
)
LISTING_HTML = (
    FIXTURES / "event_upcoming_listing.html"
).read_text(encoding="utf-8")
MATCH_HTML = (FIXTURES / "match_page_upcoming.html").read_text(
    encoding="utf-8"
)
EMPTY_LISTING_HTML = "<html><body>no matches</body></html>"
NOW = datetime(2027, 1, 11, 3, 0, 0)


class _FakeFetcher:
    """Dict-backed fetch_page recorder that counts calls by URL kind."""

    def __init__(self, html_by_url):
        """Store the URL -> HTML mapping and reset the call log.

        Args:
            html_by_url: Mapping URL -> HTML string to serve.

        Returns:
            Nothing; only stores state.
        """
        self.html_by_url = dict(html_by_url)
        self.calls = []

    def fetch(self, url, use_cache=True, force_refresh=False):
        """Record and serve one URL as the resolver would fetch it.

        Args:
            url: The URL being fetched.
            use_cache: Ignored; recorded callers always pass False.
            force_refresh: Ignored cache flag.

        Returns:
            The mapped HTML string.

        Raises:
            KeyError: If ``url`` is not in the mapping.
        """
        if url == vlr.ROBOTS_URL:
            self.calls.append(("robots", url))
            return "User-agent: *\nAllow: /\n"
        if "/event/matches/" in url:
            self.calls.append(("listing", url))
        else:
            self.calls.append(("match", url))
        return self.html_by_url[url]

    def count(self, kind):
        """Return how many calls of ``kind`` were recorded.

        Args:
            kind: One of ``"robots"``, ``"listing"`` or ``"match"``.

        Returns:
            The integer call count.

        Raises:
            Nothing.
        """
        return sum(1 for recorded, _ in self.calls if recorded == kind)


def _listing_match_urls(listing_html=LISTING_HTML):
    """Return the absolute match URLs in a listing fixture, in order.

    Args:
        listing_html: The event listing HTML.

    Returns:
        A list of absolute match URLs.

    Raises:
        Nothing.
    """
    return [
        item.url
        if item.url.startswith("http")
        else vlr.BASE_URL + item.url
        for item in vlr.parse_event_listing_items(listing_html)
    ]


def _full_mapping(listing_html=LISTING_HTML, overrides=None):
    """Build a URL -> HTML mapping for a full fixture run.

    Args:
        listing_html: The listing HTML to serve for ``LISTING_URL``.
        overrides: Optional mapping of absolute match URL -> HTML that
            replaces the default upcoming match page.

    Returns:
        A dict mapping the listing URL and every listed match URL to
        HTML strings.

    Raises:
        Nothing.
    """
    mapping = {LISTING_URL: listing_html}
    for url in _listing_match_urls():
        mapping[url] = MATCH_HTML
    if overrides:
        mapping.update(overrides)
    return mapping


def _tbd_match_html(scheduled_at):
    """Build a TBD-team match page scheduled at ``scheduled_at``.

    Args:
        scheduled_at: The naive UTC datetime to put in data-utc-ts.

    Returns:
        The modified match-page HTML with team2's href removed.

    Raises:
        Nothing for the saved fixture shape.
    """
    soup = BeautifulSoup(MATCH_HTML, "lxml")
    links = soup.select(".match-header-link")
    links[1]["href"] = ""
    stamp = scheduled_at.strftime("%Y-%m-%d %H:%M:%S")
    for element in soup.select("[data-utc-ts]"):
        element["data-utc-ts"] = stamp
    return str(soup)


def _first_tbd_url(listing_html=LISTING_HTML):
    """Return the first listed match URL whose card shows a TBD team.

    Args:
        listing_html: The listing HTML to inspect.

    Returns:
        The absolute match URL string.

    Raises:
        StopIteration: If the fixture has no TBD card.
    """
    for card in BeautifulSoup(listing_html, "lxml").select(
        "a.wf-module-item.match-item"
    ):
        names = [
            " ".join(el.get_text(" ", strip=True).split())
            for el in card.select(".match-item-vs-team-name")
        ]
        if "TBD" in names:
            href = card.get("href")
            return href if href.startswith("http") else vlr.BASE_URL + href
    raise StopIteration("no TBD card in listing fixture")


def _mutate_tbd_team_to_resolved(listing_html):
    """Replace the first TBD team-name text with a resolved team name.

    Args:
        listing_html: The listing HTML to modify.

    Returns:
        The modified HTML string.

    Raises:
        Nothing.
    """
    soup = BeautifulSoup(listing_html, "lxml")
    for element in soup.select(".match-item-vs-team-name"):
        if " ".join(element.get_text(" ", strip=True).split()) == "TBD":
            element.string = "Resolved Team"
            break
    return str(soup)


def _mutate_first_eta(listing_html):
    """Change the first card's countdown ETA text only.

    Args:
        listing_html: The listing HTML to modify.

    Returns:
        The modified HTML string.

    Raises:
        Nothing for the fixture shape.
    """
    soup = BeautifulSoup(listing_html, "lxml")
    eta = soup.select_one(".ml-eta")
    eta.string = "1d 1h"
    return str(soup)


def _run_once(
    monkeypatch,
    tmp_path,
    *,
    mode,
    state_db,
    now,
    mapping,
    event_urls=(LISTING_URL,),
    name="out",
):
    """Run the resolver, persist state and write both output files.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        tmp_path: The pytest temporary directory.
        mode: ``"full"`` or ``"incremental"``.
        state_db: Path to the temporary SQLite state database.
        now: The injected naive-UTC clock.
        mapping: URL -> HTML mapping served by the fake fetcher.
        event_urls: Event listing URLs to resolve.
        name: Subdirectory under ``tmp_path`` for the output files.

    Returns:
        A ``(run, fetcher, fixtures_bytes, tbd_bytes)`` tuple.

    Raises:
        Nothing expected for valid fixture inputs.
    """
    fetcher = _FakeFetcher(mapping)
    monkeypatch.setattr(vlr, "fetch_page", fetcher.fetch)
    fetcher.fetch(vlr.ROBOTS_URL)
    robots = RobotFileParser()
    robots.parse(["User-agent: *", "Allow: /"])
    state = cache.get_upcoming_state(None, db_path=state_db)
    run = get_upcoming_fixtures(
        event_urls,
        robots,
        sleep=lambda _seconds: None,
        state=state,
        mode=mode,
        now=now,
    )
    if run.state_updates:
        cache.set_upcoming_state(run.state_updates, db_path=state_db)
    out_dir = tmp_path / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures_path = out_dir / "upcoming_fixtures.json"
    tbd_path = out_dir / "tbd_fixtures.json"
    write_fixtures_file(
        fixtures_path,
        run,
        now.isoformat(timespec="seconds"),
        event_urls,
    )
    write_tbd_file(tbd_path, run)
    return (
        run,
        fetcher,
        fixtures_path.read_bytes(),
        tbd_path.read_bytes(),
    )


def test_v10_full_then_immediate_incremental_and_byte_identical(
    monkeypatch, tmp_path
):
    # (i) full run fetches the listing and all 31 match pages;
    # (ii) immediate incremental fetches the listing only, reuses all
    # matches, and writes byte-identical outputs; (vii) an empty state
    # DB in incremental mode equals the full run.
    db = tmp_path / "state.sqlite3"
    mapping = _full_mapping()
    full_run, full_fetch, full_fixtures, full_tbd = _run_once(
        monkeypatch,
        tmp_path,
        mode="full",
        state_db=db,
        now=NOW,
        mapping=mapping,
        name="full",
    )
    assert full_fetch.count("robots") == 1
    assert full_fetch.count("listing") == 1
    assert full_fetch.count("match") == 31
    assert len(full_run.fixtures) == 31
    assert full_run.tbd_fixtures == []

    inc_run, inc_fetch, inc_fixtures, inc_tbd = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW,
        mapping=mapping,
        name="incremental",
    )
    assert inc_fetch.count("robots") == 1
    assert inc_fetch.count("listing") == 1
    assert inc_fetch.count("match") == 0
    assert inc_run.fetched_matches == 0
    assert inc_run.reused_matches == 31
    assert inc_run.skipped_listings == 0
    assert inc_fixtures == full_fixtures
    assert inc_tbd == full_tbd

    fresh_db = tmp_path / "fresh.sqlite3"
    empty_run, empty_fetch, empty_fixtures, empty_tbd = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=fresh_db,
        now=NOW,
        mapping=mapping,
        name="empty-state",
    )
    assert empty_fetch.count("robots") == 1
    assert empty_fetch.count("listing") == 1
    assert empty_fetch.count("match") == 31
    assert empty_run.fetched_matches == 31
    assert empty_fixtures == full_fixtures
    assert empty_tbd == full_tbd


def test_v10_one_resolved_card_refetches_exactly_one_match(
    monkeypatch, tmp_path
):
    # (iii) resolving one TBD card's team changes its fingerprint, so
    # exactly one match page is re-fetched.
    db = tmp_path / "state.sqlite3"
    mapping = _full_mapping()
    _run_once(
        monkeypatch,
        tmp_path,
        mode="full",
        state_db=db,
        now=NOW,
        mapping=mapping,
        name="seed",
    )
    changed = _mutate_tbd_team_to_resolved(LISTING_HTML)
    run, fetcher, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW,
        mapping=_full_mapping(changed),
        name="resolved",
    )
    assert fetcher.count("listing") == 1
    assert fetcher.count("match") == 1
    assert run.fetched_matches == 1
    assert run.reused_matches == 30


def test_v10_eta_only_change_refetches_no_match(
    monkeypatch, tmp_path
):
    # (iv) an ETA-only listing change leaves every fingerprint stable:
    # listing fetched, zero match pages.
    db = tmp_path / "state.sqlite3"
    _run_once(
        monkeypatch,
        tmp_path,
        mode="full",
        state_db=db,
        now=NOW,
        mapping=_full_mapping(),
        name="seed",
    )
    changed = _mutate_first_eta(LISTING_HTML)
    run, fetcher, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW,
        mapping=_full_mapping(changed),
        name="eta",
    )
    assert fetcher.count("listing") == 1
    assert fetcher.count("match") == 0
    assert run.reused_matches == 31


def test_v10_stored_fetched_at_24h_old_refetches(monkeypatch, tmp_path):
    # (v) a stored fetched_at at least 24 h old forces re-fetching all
    # match pages.
    db = tmp_path / "state.sqlite3"
    _run_once(
        monkeypatch,
        tmp_path,
        mode="full",
        state_db=db,
        now=NOW,
        mapping=_full_mapping(),
        name="seed",
    )
    rows = cache.get_upcoming_state(None, db_path=db)
    stale = (NOW - timedelta(hours=24)).isoformat(timespec="seconds")
    for key, row in rows.items():
        if key.startswith("match:"):
            row["fetched_at"] = stale
    cache.set_upcoming_state(rows, db_path=db)
    run, fetcher, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW,
        mapping=_full_mapping(),
        name="stale",
    )
    assert fetcher.count("listing") == 1
    assert fetcher.count("match") == 31
    assert run.fetched_matches == 31


def test_v10_empty_listing_skipped_until_six_hours(
    monkeypatch, tmp_path
):
    # (vi) two consecutive empty fetches are needed before the skip
    # starts; after that the listing is skipped while the last fetch is
    # under 6 h old and fetched once 6 h have passed.
    db = tmp_path / "state.sqlite3"
    mapping = {LISTING_URL: EMPTY_LISTING_HTML}
    _, first_fetch, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="full",
        state_db=db,
        now=NOW,
        mapping=mapping,
        name="empty-full",
    )
    assert first_fetch.count("listing") == 1
    run, confirm_fetch, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW + timedelta(minutes=30),
        mapping=mapping,
        name="empty-confirm",
    )
    assert confirm_fetch.count("listing") == 1
    assert run.skipped_listings == 0
    run, skip_fetch, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW + timedelta(hours=5, minutes=59),
        mapping=mapping,
        name="empty-skip",
    )
    assert skip_fetch.count("robots") == 1
    assert skip_fetch.count("listing") == 0
    assert skip_fetch.count("match") == 0
    assert run.skipped_listings == 1
    run, due_fetch, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW + timedelta(hours=6, minutes=30),
        mapping=mapping,
        name="empty-due",
    )
    assert due_fetch.count("listing") == 1
    assert run.skipped_listings == 0


def test_v10_transient_empty_listing_after_nonempty_refetched(
    monkeypatch, tmp_path
):
    # A >0 -> 0 transition is re-fetched on the next run (so one
    # transient empty page does not hide an event for 6 h); only a
    # second consecutive empty fetch allows the skip to start.
    db = tmp_path / "state.sqlite3"
    _run_once(
        monkeypatch,
        tmp_path,
        mode="full",
        state_db=db,
        now=NOW,
        mapping=_full_mapping(),
        name="seed",
    )
    empty_mapping = {LISTING_URL: EMPTY_LISTING_HTML}
    first, first_fetch, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW + timedelta(minutes=30),
        mapping=empty_mapping,
        name="first-empty",
    )
    assert first_fetch.count("listing") == 1
    assert first.skipped_listings == 0
    second, second_fetch, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW + timedelta(minutes=60),
        mapping=empty_mapping,
        name="confirm-empty",
    )
    assert second_fetch.count("listing") == 1
    assert second.skipped_listings == 0
    third, third_fetch, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW + timedelta(minutes=90),
        mapping=empty_mapping,
        name="skip-empty",
    )
    assert third_fetch.count("listing") == 0
    assert third.skipped_listings == 1


def test_v10_tbd_slot_within_three_hours_refetched(
    monkeypatch, tmp_path
):
    # (viii) a stored TBD outcome within the next 3 h is re-fetched.
    db = tmp_path / "state.sqlite3"
    tbd_url = _first_tbd_url()
    tbd_html = _tbd_match_html(NOW + timedelta(hours=1))
    mapping = _full_mapping(overrides={tbd_url: tbd_html})
    full_run, _, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="full",
        state_db=db,
        now=NOW,
        mapping=mapping,
        name="tbd-full",
    )
    tbd_ids = {fixture.match_id for fixture in full_run.tbd_fixtures}
    assert tbd_ids
    run, fetcher, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW,
        mapping=mapping,
        name="tbd-inc",
    )
    assert fetcher.count("listing") == 1
    assert fetcher.count("match") == 1
    assert run.fetched_matches == 1
    assert run.reused_matches == 30
    assert {fixture.match_id for fixture in run.tbd_fixtures} == tbd_ids


def test_v10_count_table(monkeypatch, tmp_path, capsys):
    # Print the per-run count table for report.md (visible with -s).
    db = tmp_path / "table.sqlite3"
    mapping = _full_mapping()
    rows = []
    _, fetcher, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="full",
        state_db=db,
        now=NOW,
        mapping=mapping,
        name="t-full",
    )
    rows.append(
        ("full", fetcher.count("robots"), fetcher.count("listing"),
         fetcher.count("match"))
    )
    _, fetcher, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=db,
        now=NOW,
        mapping=mapping,
        name="t-inc",
    )
    rows.append(
        ("incremental (unchanged)", fetcher.count("robots"),
         fetcher.count("listing"), fetcher.count("match"))
    )
    tbd_url = _first_tbd_url()
    tbd_html = _tbd_match_html(NOW + timedelta(hours=1))
    tbd_map = _full_mapping(overrides={tbd_url: tbd_html})
    tbd_db = tmp_path / "tbd-table.sqlite3"
    _run_once(
        monkeypatch,
        tmp_path,
        mode="full",
        state_db=tbd_db,
        now=NOW,
        mapping=tbd_map,
        name="t-tbd-seed",
    )
    _, fetcher, _, _ = _run_once(
        monkeypatch,
        tmp_path,
        mode="incremental",
        state_db=tbd_db,
        now=NOW,
        mapping=tbd_map,
        name="t-tbd",
    )
    rows.append(
        ("incremental (one TBD hot)", fetcher.count("robots"),
         fetcher.count("listing"), fetcher.count("match"))
    )
    assert rows[2][3] == 1
    print("V10 per-run request counts:")
    for label, robots, listings, matches in rows:
        print(
            f"  {label}: robots={robots} listing={listings} "
            f"match={matches} total={robots + listings + matches}"
        )
    assert rows[0][3] == 31
    assert rows[1][3] == 0
