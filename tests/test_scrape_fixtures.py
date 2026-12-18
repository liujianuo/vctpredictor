"""Tests for the P17 upcoming-fixture scraper CLI (drivers/scrape_fixtures.py).

No live network: the driver's dependencies (robots fetch, event scraping,
config.ACTIVE) are monkeypatched, mirroring tests/test_scrape.py. The
success path runs the real resolver with a dict-backed ``vlr.fetch_page``
and asserts the written file round-trips through the P5 export reader.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from urllib.robotparser import RobotFileParser

from drivers import export_predictions as ep
from drivers import scrape_fixtures as sf
from scraper import upcoming, vlr

FIXTURES = Path(__file__).parent / "fixtures"

UPCOMING_HTML = (FIXTURES / "match_page_upcoming.html").read_text(
    encoding="utf-8"
)

UPCOMING_URL = (
    "https://www.vlr.gg/731400/fut-esports-vs-karmine-corp-"
    "vct-2026-emea-stage-2-ubf"
)
EVENT_URL = (
    "https://www.vlr.gg/event/matches/2976/vct-2026-emea-stage-2/"
    "?group=upcoming"
)
EVENT_URL_2 = (
    "https://www.vlr.gg/event/matches/2863/vct-2026-emea-stage-1/"
    "?group=upcoming"
)


class _FakeConfig:
    """Minimal stand-in for ``config.ACTIVE`` exposing ``fixture_event_urls``.

    Lets tests point the driver at a fixed URL list without touching the
    real ``config.json`` (and without the lazy ``config.ACTIVE`` load
    firing at an unexpected moment).
    """

    def __init__(self, urls):
        """Store the fixture event URLs.

        Args:
            urls: Iterable of event URL strings, stored as a tuple.

        Returns:
            Nothing; the constructor only stores state.
        """
        self.fixture_event_urls = tuple(urls)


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
        An HTML string ``vlr.parse_event_match_links`` can extract the
        links from.

    Raises:
        Nothing.
    """
    links = "\n".join(
        f'<a class="wf-module-item match-item" href="{href}">match</a>'
        for href in hrefs
    )
    return f"<html><body>{links}</body></html>"


def _patch_sleep(monkeypatch):
    """Make the real resolver run without actually sleeping.

    The resolver's ``sleep`` default is bound at import time to the real
    ``time.sleep``, so patching ``time.sleep`` after the fact would not
    change it. Instead this wraps the resolver to inject a no-op when the
    driver (which passes no ``sleep``) calls it.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        Nothing; patches ``sf.upcoming.get_upcoming_fixtures``.

    Raises:
        Nothing.
    """
    real = upcoming.get_upcoming_fixtures

    def no_sleep_get(event_urls, robots_parser, *, sleep=None):
        if sleep is None:
            sleep = lambda _seconds: None
        return real(event_urls, robots_parser, sleep=sleep)

    monkeypatch.setattr(sf.upcoming, "get_upcoming_fixtures", no_sleep_get)


def _success_html_by_url():
    """Return the URL->HTML dict for a one-upcoming-match success run.

    Args:
        Nothing.

    Returns:
        A dict mapping the event listing URL to inline listing HTML and
        the upcoming match URL to the real fixture HTML.

    Raises:
        Nothing.
    """
    return {
        EVENT_URL: _listing_html(
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf"
        ),
        UPCOMING_URL: UPCOMING_HTML,
    }


def _install_fetch(monkeypatch, html_by_url):
    """Install a dict-backed ``vlr.fetch_page``.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        html_by_url: Mapping URL -> HTML string to return.

    Returns:
        Nothing; patches ``vlr.fetch_page``.

    Raises:
        KeyError: If a URL not in ``html_by_url`` is fetched (surfaced
            from the fake when the driver/resolver fetch it).
    """

    def fake_fetch(url, use_cache=True, force_refresh=False):
        return html_by_url[url]

    monkeypatch.setattr(vlr, "fetch_page", fake_fetch)


def _run_success(monkeypatch, tmp_path, *, urls=(EVENT_URL,)):
    """Run the driver over the one-upcoming-match fixture and return raw JSON.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        tmp_path: The pytest temporary directory (output parent).
        urls: The event URL(s) to configure on the fake config.

    Returns:
        The parsed JSON object of the written file.

    Raises:
        AssertionError: If the run does not exit 0.
    """
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig(urls))
    _patch_sleep(monkeypatch)
    _install_fetch(monkeypatch, _success_html_by_url())
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    assert sf.main(["--output-dir", str(tmp_path), "--version", "v1"]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Success path / round-trip through the P5 reader
# --------------------------------------------------------------------------


def test_success_run_round_trips_through_export_reader(monkeypatch, tmp_path):
    # The written file must load as JSON and pass
    # drivers.export_predictions.read_fixtures with zero invalid records,
    # using an as_of before the fixture so nothing is past-dropped; and
    # every record must pass parse_fixture_record individually.
    raw = _run_success(monkeypatch, tmp_path)
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    as_of = datetime(2026, 8, 1, 0, 0, 0)
    specs, stats = ep.read_fixtures(out, as_of)
    assert stats.n_invalid == 0
    assert stats.n_dropped_past == 0
    assert [spec.match_id for spec in specs] == ["731400"]
    for record in raw["fixtures"]:
        ep.parse_fixture_record(record)


def test_success_file_carries_extra_keys(monkeypatch, tmp_path):
    # The three per-record extras (team_a_name, team_b_name, url) and the
    # top-level scraped_at / source_event_urls must all be present.
    raw = _run_success(monkeypatch, tmp_path)
    record = raw["fixtures"][0]
    for key in ("team_a_name", "team_b_name", "url"):
        assert key in record
    assert "scraped_at" in raw
    assert raw["source_event_urls"] == [EVENT_URL]


# --------------------------------------------------------------------------
# --event-url override
# --------------------------------------------------------------------------


def test_event_url_flag_overrides_config(monkeypatch, tmp_path, caplog):
    # When --event-url is given, config.ACTIVE.fixture_event_urls must be
    # ignored. Point config at an empty list (which would otherwise
    # produce an empty file) and pass the real URL via the flag.
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig(()))
    _patch_sleep(monkeypatch)
    _install_fetch(monkeypatch, _success_html_by_url())
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    rc = sf.main(
        [
            "--output-dir",
            str(tmp_path),
            "--version",
            "v1",
            "--event-url",
            EVENT_URL,
        ]
    )
    assert rc == 0
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert [f["match_id"] for f in raw["fixtures"]] == ["731400"]


# --------------------------------------------------------------------------
# Failure paths — exit codes and all-or-nothing write
# --------------------------------------------------------------------------


def test_robots_fetch_failure_exits_2_and_writes_nothing(
    monkeypatch, tmp_path
):
    # A robots.txt fetch failure aborts before any event is touched and
    # writes no file.
    def raise_robots_error():
        raise vlr.VlrFetchError("robots.txt unreachable")

    monkeypatch.setattr(vlr, "fetch_robots_parser", raise_robots_error)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig([EVENT_URL]))
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    assert sf.main(["--output-dir", str(tmp_path), "--version", "v1"]) == 2
    assert not out.exists()


def test_robots_block_exits_5_and_writes_nothing(monkeypatch, tmp_path):
    # A vlr.gg 403/429 on robots.txt is a block, not a retryable fetch
    # error: exit 5, nothing written, and no event URL is touched.
    def raise_blocked():
        raise vlr.VlrBlockedError("robots.txt: HTTP 403")

    def fail_resolver(*args, **kwargs):
        raise AssertionError("resolver must not run after a block")

    monkeypatch.setattr(vlr, "fetch_robots_parser", raise_blocked)
    monkeypatch.setattr(vlr, "reset_block_tracking", lambda: None)
    monkeypatch.setattr(sf.upcoming, "get_upcoming_fixtures", fail_resolver)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig([EVENT_URL]))
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    assert sf.main(["--output-dir", str(tmp_path), "--version", "v1"]) == 5
    assert not out.exists()


def test_resolver_block_exits_5_and_writes_nothing(monkeypatch, tmp_path):
    # A VlrBlockedError raised during the fixture scrape (403/429 on a
    # page or repeated 5xx) stops the run with exit 5 and writes no file.
    def raise_blocked(*args, **kwargs):
        raise vlr.VlrBlockedError("page: HTTP 429")

    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(vlr, "reset_block_tracking", lambda: None)
    monkeypatch.setattr(sf.upcoming, "get_upcoming_fixtures", raise_blocked)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig([EVENT_URL]))
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    assert sf.main(["--output-dir", str(tmp_path), "--version", "v1"]) == 5
    assert not out.exists()


def test_main_resets_block_tracking_before_robots_fetch(
    monkeypatch, tmp_path
):
    # The consecutive-5xx counter is reset at the start of every run,
    # before the robots.txt request is made.
    calls = []

    def fake_reset():
        calls.append("reset")

    def fake_robots():
        calls.append("robots")
        return _permissive_robots()

    monkeypatch.setattr(vlr, "reset_block_tracking", fake_reset)
    monkeypatch.setattr(vlr, "fetch_robots_parser", fake_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig(()))
    assert sf.main(["--output-dir", str(tmp_path), "--version", "v1"]) == 0
    assert calls == ["reset", "robots"]


def test_per_match_failure_exits_1_and_preserves_existing_file(
    monkeypatch, tmp_path
):
    # A per-match fetch failure gives exit 1 and, because the write is
    # all-or-nothing, a pre-existing file is byte-identical afterwards.
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig([EVENT_URL]))
    _patch_sleep(monkeypatch)
    broken_url = "https://www.vlr.gg/999999/broken-match"
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf",
            "/999999/broken-match",
        ),
        UPCOMING_URL: UPCOMING_HTML,
    }

    def fake_fetch(url, use_cache=True, force_refresh=False):
        if url == broken_url:
            raise vlr.VlrFetchError("network down")
        return html_by_url[url]

    monkeypatch.setattr(vlr, "fetch_page", fake_fetch)
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("existing bytes\n", encoding="utf-8")
    assert sf.main(["--output-dir", str(tmp_path), "--version", "v1"]) == 1
    assert out.read_text(encoding="utf-8") == "existing bytes\n"


def test_robots_disallowed_only_exits_3_and_file_untouched(
    monkeypatch, tmp_path
):
    # A robots-disallowed event URL (with no fetch/parse failure) gives
    # exit 3 and leaves an existing file untouched.
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig([EVENT_URL]))
    _patch_sleep(monkeypatch)

    def disallow(url, rp=None):
        raise vlr.VlrRobotsError(f"robots.txt disallows fetching {url}")

    monkeypatch.setattr(vlr, "assert_allowed", disallow)
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("existing bytes\n", encoding="utf-8")
    assert sf.main(["--output-dir", str(tmp_path), "--version", "v1"]) == 3
    assert out.read_text(encoding="utf-8") == "existing bytes\n"


def test_no_configured_events_writes_empty_file_and_warns(
    monkeypatch, tmp_path, caplog
):
    # Off-season (zero configured event URLs) is a success state: exit 0,
    # "fixtures": [], and a WARNING names the empty configuration.
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig(()))
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    assert sf.main(["--output-dir", str(tmp_path), "--version", "v1"]) == 0
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["fixtures"] == []
    assert "no fixture event URLs configured" in caplog.text


def test_atomic_write_failure_preserves_old_file_and_no_temp(
    monkeypatch, tmp_path
):
    # If os.replace fails, main catches the OSError and returns 1;
    # write_fixtures_file's finally must have removed the temp file and
    # left the old file intact.
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig([EVENT_URL]))
    _patch_sleep(monkeypatch)
    _install_fetch(monkeypatch, _success_html_by_url())
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("old bytes\n", encoding="utf-8")

    def boom_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(sf.os, "replace", boom_replace)
    assert sf.main(["--output-dir", str(tmp_path), "--version", "v1"]) == 1
    assert out.read_text(encoding="utf-8") == "old bytes\n"
    assert list(out.parent.glob("*.tmp")) == []
