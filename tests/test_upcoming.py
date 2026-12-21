"""Tests for the P17 upcoming-fixture resolver (scraper/upcoming.py).

No live network: parsing tests run against the saved HTML fixtures, and
orchestration tests monkeypatch ``vlr.fetch_page`` with an inline
listing HTML plus the real match-page fixtures. The injected ``sleep``
is always a recording no-op so nothing actually waits.
"""

from dataclasses import replace
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pytest
from bs4 import BeautifulSoup

from scraper import cache, vlr
from scraper.models import Match, Team
from scraper.upcoming import (
    ExclusionReason,
    TbdFixture,
    UpcomingFixture,
    UpcomingRun,
    get_upcoming_fixtures,
    match_to_fixture,
)

FIXTURES = Path(__file__).parent / "fixtures"

UPCOMING_HTML = (FIXTURES / "match_page_upcoming.html").read_text(
    encoding="utf-8"
)
MATCH_HTML = (FIXTURES / "match_page.html").read_text(encoding="utf-8")
BO5_HTML = (FIXTURES / "match_page_bo5.html").read_text(encoding="utf-8")

UPCOMING_URL = (
    "https://www.vlr.gg/731400/fut-esports-vs-karmine-corp-"
    "vct-2026-emea-stage-2-ubf"
)
MATCH_URL = (
    "https://www.vlr.gg/712803/fut-esports-vs-natus-vincere-"
    "vct-2026-emea-stage-2-w1"
)
BO5_URL = (
    "https://www.vlr.gg/742478/gen-g-vs-nongshim-redforce-"
    "vct-2026-pacific-stage-2-ubsf"
)
EVENT_URL = (
    "https://www.vlr.gg/event/matches/2976/vct-2026-emea-stage-2/"
    "?group=upcoming"
)
EVENT_URL_2 = (
    "https://www.vlr.gg/event/matches/2863/vct-2026-emea-stage-1/"
    "?group=upcoming"
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _upcoming_match() -> Match:
    """Parse the real upcoming match fixture once for mutation.

    Args:
        Nothing.

    Returns:
        The parsed ``Match`` from ``match_page_upcoming.html``
        (upcoming, FUT Esports vs Karmine Corp, Bo3, scheduled
        2026-08-28 10:00:00 UTC).

    Raises:
        Nothing for a well-formed fixture.
    """
    return vlr.parse_match(UPCOMING_HTML, UPCOMING_URL)


def _permissive_robots() -> RobotFileParser:
    """Build a robots parser with no rules, i.e. every URL allowed.

    Args:
        Nothing.

    Returns:
        An empty parsed :class:`RobotFileParser`.

    Raises:
        Nothing.
    """
    rp = RobotFileParser()
    rp.parse([])
    return rp


def _listing_html(*hrefs) -> str:
    """Build a minimal event listing page with the given match links.

    Args:
        hrefs: Relative match URLs to render as
            ``a.wf-module-item.match-item`` elements, in order.

    Returns:
        An HTML string ``parse_event_match_links`` can extract the
        links from.

    Raises:
        Nothing.
    """
    links = "\n".join(
        f'<a class="wf-module-item match-item" href="{href}">match</a>'
        for href in hrefs
    )
    return f"<html><body>{links}</body></html>"


def _strip_team_href(html: str, team_index: int = 1) -> str:
    """Remove the team href from one ``.match-header-link`` of a page.

    Used to build the TBD-team variant of the upcoming fixture: with
    the ``href`` gone, ``vlr._parse_team`` finds the name but no
    ``/team/<id>``, so ``team_id`` becomes ``None`` (verified against
    ``_parse_team``'s implementation, which regexes ``/team/(\\d+)``
    from ``link_el.get("href")``).

    Args:
        html: The match page HTML to modify.
        team_index: Index into the ``.match-header-link`` elements to
            strip (``0`` = team1, ``1`` = team2).

    Returns:
        The modified HTML string with that team link's ``href`` set to
        the empty string.

    Raises:
        Nothing for a page with at least ``team_index + 1`` team links.
    """
    soup = BeautifulSoup(html, "lxml")
    links = soup.select(".match-header-link")
    links[team_index]["href"] = ""
    return str(soup)


def _rewrite_upcoming_utc(html: str, new_utc: str) -> str:
    """Rewrite every ``data-utc-ts`` attribute in a match page.

    Used to build a second, later-scheduled upcoming match from a copy
    of the real fixture, so the sort test has two distinct
    ``scheduled_at`` values.

    Args:
        html: The match page HTML to modify.
        new_utc: The replacement ``data-utc-ts`` value, e.g.
            ``"2026-08-29 10:00:00"``.

    Returns:
        The modified HTML string.

    Raises:
        Nothing.
    """
    soup = BeautifulSoup(html, "lxml")
    for el in soup.select("[data-utc-ts]"):
        el["data-utc-ts"] = new_utc
    return str(soup)


def _no_sleep(_seconds):
    """No-op sleep stand-in recording nothing.

    Used as the injected ``sleep`` so orchestration tests run without
    real delays.

    Args:
        _seconds: The delay value (``vlr.POLITE_DELAY_SECONDS``),
            deliberately ignored.

    Returns:
        None.

    Raises:
        Nothing.
    """


def _boom(*_args, **_kwargs):
    """Raise AssertionError if a forbidden cache function is called.

    Installed over ``cache.set_cached_page`` / ``set_cached_match`` /
    ``get_cached_match`` so any resolver call into the cache fails the
    test loudly.

    Args:
        _args: Any positional arguments (ignored).
        _kwargs: Any keyword arguments (ignored).

    Returns:
        Nothing (always raises).

    Raises:
        AssertionError: Always.
    """
    raise AssertionError("cache must not be touched by the resolver")


# --------------------------------------------------------------------------
# match_to_fixture — the exact D7 record
# --------------------------------------------------------------------------


def test_match_to_fixture_upcoming_exact_record():
    # The real upcoming fixture must convert to the exact D7 record:
    # match id from the URL, event name, naive-UTC second-precision
    # scheduled_at, Bo3, team ids/names in left/right order and url.
    fixture = match_to_fixture(_upcoming_match())
    assert isinstance(fixture, UpcomingFixture)
    assert fixture.to_record() == {
        "match_id": "731400",
        "event": "VCT 2026: EMEA Stage 2",
        "scheduled_at": "2026-08-28T10:00:00",
        "best_of": "Bo3",
        "team_a_id": "1184",
        "team_b_id": "8877",
        "team_a_name": "FUT Esports",
        "team_b_name": "Karmine Corp",
        "url": UPCOMING_URL,
        "series_stage": "Playoffs: Upper Final",
    }


def test_match_to_fixture_completed_is_not_upcoming():
    # match_page.html is a completed match; the first D6 rule wins.
    match = vlr.parse_match(MATCH_HTML, MATCH_URL)
    assert match_to_fixture(match) == ExclusionReason.NOT_UPCOMING


def test_match_to_fixture_bo5_page_is_completed_not_upcoming():
    # match_page_bo5.html is a completed Bo5; re-parsing it must be
    # excluded as not_upcoming before any format check runs.
    match = vlr.parse_match(BO5_HTML, BO5_URL)
    assert match.best_of == "Bo5"
    assert match_to_fixture(match) == ExclusionReason.NOT_UPCOMING


def test_match_to_fixture_bo5_kept_when_upcoming():
    # Bo5 is kept (D6 rule 5 lists it); only a completed Bo5 is
    # dropped, via rule 1. Build an upcoming Bo5 by mutating the real
    # upcoming match and assert it is kept with best_of intact.
    match = replace(_upcoming_match(), best_of="Bo5")
    fixture = match_to_fixture(match)
    assert isinstance(fixture, UpcomingFixture)
    assert fixture.best_of == "Bo5"


def test_match_to_fixture_no_schedule_is_excluded():
    # date=None (no data-utc-ts) is the second D6 rule.
    match = replace(_upcoming_match(), date=None)
    assert match_to_fixture(match) == ExclusionReason.NO_SCHEDULED_TIME


@pytest.mark.parametrize("team_index", [0, 1])
def test_match_to_fixture_tbd_team_is_excluded(team_index):
    # A missing team_id on either side is tbd_team (rule 3), checked
    # after the schedule rule.
    match = _upcoming_match()
    stripped = replace(
        match,
        team1=Team(name=match.team1.name, team_id=None),
    ) if team_index == 0 else replace(
        match,
        team2=Team(name=match.team2.name, team_id=None),
    )
    assert match_to_fixture(stripped) == ExclusionReason.TBD_TEAM


def test_match_to_fixture_same_team_is_excluded():
    # Equal team ids on both sides is a defensive drop (rule 4).
    match = _upcoming_match()
    match = replace(
        match,
        team2=Team(name=match.team2.name, team_id=match.team1.team_id),
    )
    assert match_to_fixture(match) == ExclusionReason.SAME_TEAM


@pytest.mark.parametrize("best_of", [None, "Bo7"])
def test_match_to_fixture_unsupported_format_is_excluded(best_of):
    # Only Bo1/Bo3/Bo5 are supported (rule 5); None or Bo7 is dropped.
    match = replace(_upcoming_match(), best_of=best_of)
    assert match_to_fixture(match) == ExclusionReason.UNSUPPORTED_FORMAT


def test_match_to_fixture_live_is_not_upcoming():
    # A live match is not a scheduled fixture (rule 1).
    match = replace(_upcoming_match(), status="live")
    assert match_to_fixture(match) == ExclusionReason.NOT_UPCOMING


def test_match_to_fixture_rule_order_first_failure_wins():
    # A match that is both live and TBD must report not_upcoming
    # (rule 1), never tbd_team (rule 3) — first failing rule wins.
    match = _upcoming_match()
    match = replace(
        match,
        status="live",
        team2=Team(name=match.team2.name, team_id=None),
    )
    assert match_to_fixture(match) == ExclusionReason.NOT_UPCOMING


# --------------------------------------------------------------------------
# get_upcoming_fixtures — orchestration
# --------------------------------------------------------------------------


def _fetch_dict(monkeypatch, html_by_url, calls):
    """Install a dict-backed ``vlr.fetch_page`` recording ``(url, use_cache)``.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        html_by_url: Mapping URL -> HTML string to return.
        calls: List to append ``(url, use_cache)`` tuples to.

    Returns:
        Nothing; mutates ``monkeypatch`` and ``calls``.

    Raises:
        KeyError: If a URL not in ``html_by_url`` is fetched.
    """

    def fake_fetch(url, use_cache=True, force_refresh=False):
        calls.append((url, use_cache))
        return html_by_url[url]

    monkeypatch.setattr(vlr, "fetch_page", fake_fetch)


def test_get_upcoming_fixtures_mixed_listing(monkeypatch):
    # A listing with an upcoming match, a completed match and a
    # TBD-team match yields exactly one fixture; the other two land in
    # ``excluded`` under their respective reasons.
    tbd_url = "https://www.vlr.gg/731408/tbd-vct-2026-emea-stage-2-lbf"
    tbd_html = _strip_team_href(UPCOMING_HTML, team_index=1)
    calls = []
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf",
            "/712803/fut-esports-vs-natus-vincere-vct-2026-emea-stage-2-w1",
            "/731408/tbd-vct-2026-emea-stage-2-lbf",
        ),
        UPCOMING_URL: UPCOMING_HTML,
        MATCH_URL: MATCH_HTML,
        tbd_url: tbd_html,
    }
    _fetch_dict(monkeypatch, html_by_url, calls)
    run = get_upcoming_fixtures(
        [EVENT_URL], _permissive_robots(), sleep=_no_sleep
    )
    assert [f.match_id for f in run.fixtures] == ["731400"]
    assert run.excluded[ExclusionReason.NOT_UPCOMING] == ["712803"]
    assert run.excluded[ExclusionReason.TBD_TEAM] == ["731408"]


def test_get_upcoming_fixtures_never_uses_cache(monkeypatch):
    # Every fetch must pass use_cache=False, and none of the page/match
    # cache writers/readers may be called by the resolver.
    calls = []
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf"
        ),
        UPCOMING_URL: UPCOMING_HTML,
    }
    _fetch_dict(monkeypatch, html_by_url, calls)
    for name in ("set_cached_page", "set_cached_match", "get_cached_match"):
        monkeypatch.setattr(cache, name, _boom)
    run = get_upcoming_fixtures(
        [EVENT_URL], _permissive_robots(), sleep=_no_sleep
    )
    assert run.fixtures
    assert calls and all(use_cache is False for _, use_cache in calls)


def test_get_upcoming_fixtures_sleep_count_is_fetches_minus_one(monkeypatch):
    # One event fetch plus two match fetches = 3 fetches -> 2 sleeps.
    # The injected sleep is called before every fetch but the first.
    second_url = "https://www.vlr.gg/731999/second-match"
    second_html = _rewrite_upcoming_utc(UPCOMING_HTML, "2026-08-29 10:00:00")
    calls = []
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731999/second-match",
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf",
        ),
        second_url: second_html,
        UPCOMING_URL: UPCOMING_HTML,
    }
    _fetch_dict(monkeypatch, html_by_url, calls)
    sleeps = []

    def recording_sleep(seconds):
        sleeps.append(seconds)

    get_upcoming_fixtures(
        [EVENT_URL], _permissive_robots(), sleep=recording_sleep
    )
    assert len(sleeps) == len(calls) - 1
    assert all(seconds == vlr.POLITE_DELAY_SECONDS for seconds in sleeps)


def test_get_upcoming_fixtures_disallowed_match_not_fetched(monkeypatch):
    # A match URL disallowed by robots is recorded in
    # ``disallowed_matches`` and never fetched; the allowed match still
    # resolves.
    disallowed_url = "https://www.vlr.gg/731408/tbd-vct-2026-emea-stage-2-lbf"
    calls = []
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf",
            "/731408/tbd-vct-2026-emea-stage-2-lbf",
        ),
        UPCOMING_URL: UPCOMING_HTML,
    }
    _fetch_dict(monkeypatch, html_by_url, calls)

    def disallow(url, rp=None):
        if url == disallowed_url:
            raise vlr.VlrRobotsError(f"robots.txt disallows fetching {url}")

    monkeypatch.setattr(vlr, "assert_allowed", disallow)
    run = get_upcoming_fixtures(
        [EVENT_URL], _permissive_robots(), sleep=_no_sleep
    )
    assert run.disallowed_matches == [disallowed_url]
    assert disallowed_url not in [url for url, _ in calls]
    assert [f.match_id for f in run.fixtures] == ["731400"]


def test_get_upcoming_fixtures_match_failure_is_isolated(monkeypatch):
    # A VlrFetchError on one match page records it in ``failed_matches``
    # while the other match still resolves.
    broken_url = MATCH_URL
    calls = []
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf",
            "/712803/fut-esports-vs-natus-vincere-vct-2026-emea-stage-2-w1",
        ),
        UPCOMING_URL: UPCOMING_HTML,
    }

    def fake_fetch(url, use_cache=True, force_refresh=False):
        calls.append((url, use_cache))
        if url == broken_url:
            raise vlr.VlrFetchError("network down")
        return html_by_url[url]

    monkeypatch.setattr(vlr, "fetch_page", fake_fetch)
    run = get_upcoming_fixtures(
        [EVENT_URL], _permissive_robots(), sleep=_no_sleep
    )
    assert run.failed_matches == [broken_url]
    assert [f.match_id for f in run.fixtures] == ["731400"]


def test_get_upcoming_fixtures_event_failure_is_recorded(monkeypatch):
    # An event-level fetch failure is recorded in ``failed_events`` and
    # the run yields no fixtures rather than raising.
    def fake_fetch(url, use_cache=True, force_refresh=False):
        raise vlr.VlrFetchError("event down")

    monkeypatch.setattr(vlr, "fetch_page", fake_fetch)
    run = get_upcoming_fixtures(
        [EVENT_URL], _permissive_robots(), sleep=_no_sleep
    )
    assert run.failed_events == [EVENT_URL]
    assert run.fixtures == []


def test_get_upcoming_fixtures_dedupes_across_events(monkeypatch):
    # The same match listed in two events appears once (first wins),
    # and its URL is fetched exactly once rather than once per listing.
    calls = []
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf"
        ),
        EVENT_URL_2: _listing_html(
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf"
        ),
        UPCOMING_URL: UPCOMING_HTML,
    }
    _fetch_dict(monkeypatch, html_by_url, calls)
    run = get_upcoming_fixtures(
        [EVENT_URL, EVENT_URL_2], _permissive_robots(), sleep=_no_sleep
    )
    assert [f.match_id for f in run.fixtures] == ["731400"]
    assert [url for url, _ in calls if url == UPCOMING_URL] == [UPCOMING_URL]


def test_get_upcoming_fixtures_sorted_by_scheduled_at(monkeypatch):
    # Output is sorted by (scheduled_at, match_id) regardless of listing
    # order: the later-scheduled match is listed first, but the earlier
    # one must come out first.
    late_url = "https://www.vlr.gg/731999/second-match"
    late_html = _rewrite_upcoming_utc(UPCOMING_HTML, "2026-08-29 10:00:00")
    calls = []
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731999/second-match",
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf",
        ),
        late_url: late_html,
        UPCOMING_URL: UPCOMING_HTML,
    }
    _fetch_dict(monkeypatch, html_by_url, calls)
    run = get_upcoming_fixtures(
        [EVENT_URL], _permissive_robots(), sleep=_no_sleep
    )
    assert [f.match_id for f in run.fixtures] == ["731400", "731999"]
    assert [f.scheduled_at for f in run.fixtures] == [
        "2026-08-28T10:00:00",
        "2026-08-29T10:00:00",
    ]


def test_upcoming_run_is_constructed_with_empty_defaults():
    # UpcomingRun's list/dict fields default to empty, so callers can
    # build one for the off-season state without passing every field.
    run = UpcomingRun()
    assert run.fixtures == []
    assert run.excluded == {}
    assert run.failed_events == []
    assert run.disallowed_events == []
    assert run.failed_matches == []
    assert run.disallowed_matches == []


# --------------------------------------------------------------------------
# Module boundaries (plan item 6)
# --------------------------------------------------------------------------


def test_upcoming_module_does_not_import_layers_above_scraper():
    # scraper/upcoming.py may reach down to scraper.vlr / scraper.models
    # only; a ``from scraper.models import ...`` line must not be read
    # as a ``from models`` boundary violation, so the check is
    # line-start based.
    source = Path("scraper", "upcoming.py").read_text(encoding="utf-8")
    for line in source.splitlines():
        stripped = line.strip()
        for banned in (
            "from drivers",
            "import drivers",
            "from features",
            "import features",
            "from models",
            "import models",
            "from presentation",
            "import presentation",
        ):
            assert not stripped.startswith(banned), (
                f"scraper/upcoming.py imports {banned!r}"
            )


def test_scrape_fixtures_driver_has_no_drivers_import():
    # drivers/scrape_fixtures.py must not import another CLI driver module
    # (no driver-to-driver coupling; the atomic write is reimplemented
    # locally rather than importing a private helper). The one allowed
    # drivers edge is the shared P36 event registry helper, which the
    # plan places under drivers/ and which scrape.py imports too.
    source = Path("drivers", "scrape_fixtures.py").read_text(encoding="utf-8")
    lines = source.splitlines()
    assert "from drivers import event_registry as er" in lines
    for line in lines:
        stripped = line.strip()
        if stripped == "from drivers import event_registry as er":
            continue
        assert not stripped.startswith("from drivers"), stripped
        assert not stripped.startswith("import drivers"), stripped


def test_get_upcoming_fixtures_captures_sorted_deduped_tbd(monkeypatch):
    # A TBD-team match is still tallied in excluded["tbd_team"] and is
    # also captured as a TbdFixture; two listings for the same match id
    # are de-duplicated (first wins) and the captured list is sorted by
    # (scheduled_at, match_id).
    tbd_late_url = "https://www.vlr.gg/731409/tbd-late"
    tbd_early_url = "https://www.vlr.gg/731408/tbd-early"
    late_html = _rewrite_upcoming_utc(
        _strip_team_href(UPCOMING_HTML, team_index=1),
        "2026-08-29 10:00:00",
    )
    early_html = _strip_team_href(UPCOMING_HTML, team_index=1)
    calls = []
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731409/tbd-late",
            "/731408/tbd-early",
        ),
        EVENT_URL_2: _listing_html(
            "/731408/tbd-early",
        ),
        tbd_late_url: late_html,
        tbd_early_url: early_html,
    }
    _fetch_dict(monkeypatch, html_by_url, calls)
    run = get_upcoming_fixtures(
        [EVENT_URL, EVENT_URL_2], _permissive_robots(), sleep=_no_sleep
    )
    assert run.fixtures == []
    assert run.excluded[ExclusionReason.TBD_TEAM] == ["731409", "731408"]
    assert run.tbd_fixtures == [
        TbdFixture(
            match_id="731408",
            event="VCT 2026: EMEA Stage 2",
            scheduled_at="2026-08-28T10:00:00",
        ),
        TbdFixture(
            match_id="731409",
            event="VCT 2026: EMEA Stage 2",
            scheduled_at="2026-08-29T10:00:00",
        ),
    ]
    assert run.tbd_fixtures[0].to_record() == {
        "event": "VCT 2026: EMEA Stage 2",
        "match_id": "731408",
        "scheduled_at": "2026-08-28T10:00:00",
    }
    assert list(run.tbd_fixtures[0].to_record()) == [
        "event",
        "match_id",
        "scheduled_at",
    ]


def test_from_record_round_trips_fixture_and_tbd():
    # Both record dataclasses round-trip through from_record/to_record
    # so incremental reuse reconstructs identical outcomes.
    fixture = match_to_fixture(_upcoming_match())
    assert isinstance(fixture, UpcomingFixture)
    assert UpcomingFixture.from_record(fixture.to_record()) == fixture
    tbd = TbdFixture(
        match_id="731408",
        event="VCT 2026: EMEA Stage 2",
        scheduled_at="2026-08-28T10:00:00",
    )
    assert TbdFixture.from_record(tbd.to_record()) == tbd
