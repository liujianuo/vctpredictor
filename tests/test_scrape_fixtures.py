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

import pytest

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


# --------------------------------------------------------------------------
# tracked-events mode (P36)
# --------------------------------------------------------------------------


def _registry_event(event_id, slug, *, region="emea", status="upcoming"):
    """Build one registry event dict for tracked-fixture tests.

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


def test_tracked_events_urls_passed_to_resolver(monkeypatch, tmp_path):
    # Tracked mode passes the selected events' upcoming URLs in registry
    # order to get_upcoming_fixtures.
    policy_path, registry_path = _write_tracked_fixtures(
        tmp_path,
        [
            _registry_event(203, "vct-2077-emea-second"),
            _registry_event(201, "vct-2077-emea-first"),
            _registry_event(202, "vct-2077-intl", region="international"),
            _registry_event(204, "vct-2077-emea-done", status="completed"),
        ],
    )
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    recorded = []

    def fake_resolver(event_urls, robots_parser):
        """Record the event URLs and return an empty run.

        Args:
            event_urls: The URLs passed by the driver.
            robots_parser: The robots parser passed by the driver.

        Returns:
            An empty :class:`scraper.upcoming.UpcomingRun`.

        Raises:
            Nothing.
        """
        recorded.append(tuple(event_urls))
        return upcoming.UpcomingRun()

    monkeypatch.setattr(
        sf.upcoming, "get_upcoming_fixtures", fake_resolver
    )
    rc = sf.main(
        [
            "--output-dir",
            str(tmp_path),
            "--version",
            "v1",
            "--tracked-events",
            str(registry_path),
            "--event-policy",
            str(policy_path),
        ]
    )
    assert rc == 0
    expected = (
        (
            "https://www.vlr.gg/event/matches/203/"
            "vct-2077-emea-second/?group=upcoming"
        ),
        (
            "https://www.vlr.gg/event/matches/201/"
            "vct-2077-emea-first/?group=upcoming"
        ),
    )
    assert recorded == [expected]


def test_select_version_selects_policy_while_output_follows_version(
    monkeypatch, tmp_path
):
    # --select-version picks the policy regions; the output path still
    # follows --version.
    policy_path, registry_path = _write_tracked_fixtures(
        tmp_path,
        [
            _registry_event(301, "vct-2077-emea", region="emea"),
            _registry_event(302, "vct-2077-intl", region="international"),
        ],
    )
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    recorded = []

    def fake_resolver(event_urls, robots_parser):
        """Record the event URLs and return an empty run.

        Args:
            event_urls: The URLs passed by the driver.
            robots_parser: The robots parser passed by the driver.

        Returns:
            An empty :class:`scraper.upcoming.UpcomingRun`.

        Raises:
            Nothing.
        """
        recorded.append(tuple(event_urls))
        return upcoming.UpcomingRun()

    monkeypatch.setattr(
        sf.upcoming, "get_upcoming_fixtures", fake_resolver
    )
    rc = sf.main(
        [
            "--output-dir",
            str(tmp_path),
            "--version",
            "world",
            "--select-version",
            "site",
            "--tracked-events",
            str(registry_path),
            "--event-policy",
            str(policy_path),
        ]
    )
    assert rc == 0
    assert len(recorded) == 1
    assert any("302" in url for url in recorded[0])
    assert (tmp_path / "world" / "upcoming_fixtures.json").exists()
    assert not (tmp_path / "site").exists()


def test_tracked_events_all_completed_writes_empty_off_season_file(
    monkeypatch, tmp_path
):
    # When every selected v1 event is completed, the existing off-season
    # path writes an empty fixture list and exits 0.
    policy_path, registry_path = _write_tracked_fixtures(
        tmp_path,
        [_registry_event(204, "vct-2077-emea-done", status="completed")],
    )
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    rc = sf.main(
        [
            "--output-dir",
            str(tmp_path),
            "--version",
            "v1",
            "--tracked-events",
            str(registry_path),
            "--event-policy",
            str(policy_path),
        ]
    )
    assert rc == 0
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["fixtures"] == []
    assert raw["source_event_urls"] == []


def test_tracked_events_invalid_registry_returns_2_and_writes_nothing(
    monkeypatch, tmp_path
):
    # An invalid registry returns 2 before any HTTP and writes no file.
    policy_path, _ = _write_tracked_fixtures(tmp_path, [])
    bad_registry = tmp_path / "bad_registry.json"
    bad_registry.write_text("{not json", encoding="utf-8")
    called = []

    def recording_robots():
        """Record a robots fetch and return a permissive parser.

        Args:
            Nothing.

        Returns:
            A permissive :class:`RobotFileParser`.

        Raises:
            Nothing.
        """
        called.append("robots")
        return _permissive_robots()

    monkeypatch.setattr(vlr, "fetch_robots_parser", recording_robots)
    out = tmp_path / "v1" / "upcoming_fixtures.json"
    rc = sf.main(
        [
            "--output-dir",
            str(tmp_path),
            "--version",
            "v1",
            "--tracked-events",
            str(bad_registry),
            "--event-policy",
            str(policy_path),
        ]
    )
    assert rc == 2
    assert called == []
    assert not out.exists()


def test_parse_args_tracked_events_conflicts_with_event_url():
    # --tracked-events and --event-url are mutually exclusive.
    with pytest.raises(SystemExit):
        sf.parse_args(
            ["--tracked-events", "reg.json", "--event-url", EVENT_URL]
        )


def test_success_fixture_carries_series_stage(monkeypatch, tmp_path):
    # Regression: series_stage still flows from the match page into the
    # written upcoming fixture record.
    raw = _run_success(monkeypatch, tmp_path)
    assert raw["fixtures"][0]["series_stage"] == "Playoffs: Upper Final"


def _tbd_upcoming_html():
    """Return the upcoming fixture HTML with team2's link removed.

    Args:
        Nothing.

    Returns:
        The match-page HTML with the second ``.match-header-link`` href
        cleared so the parser sees a TBD team.

    Raises:
        Nothing for the known fixture shape.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(UPCOMING_HTML, "lxml")
    links = soup.select(".match-header-link")
    links[1]["href"] = ""
    return str(soup)


def test_tbd_out_writes_exact_sorted_payload(
    monkeypatch, tmp_path, caplog
):
    # --tbd-out writes the exact schema_version 1 sidecar on success,
    # sorted by (scheduled_at, match_id), and the summary records the
    # TBD count; the TBD match is still excluded as tbd_team.
    tbd_a_url = "https://www.vlr.gg/731409/tbd-late"
    tbd_b_url = "https://www.vlr.gg/731408/tbd-early"
    early = _tbd_upcoming_html()
    late = early.replace("data-utc-ts=\"2026-08-28 10:00:00\"",
                         "data-utc-ts=\"2026-08-29 10:00:00\"")
    html_by_url = {
        EVENT_URL: _listing_html(
            "/731409/tbd-late",
            "/731408/tbd-early",
        ),
        tbd_a_url: late,
        tbd_b_url: early,
    }
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig([EVENT_URL]))
    _patch_sleep(monkeypatch)
    _install_fetch(monkeypatch, html_by_url)
    sidecar = tmp_path / "v1" / "tbd_fixtures.json"
    with caplog.at_level(logging.INFO):
        rc = sf.main(
            [
                "--output-dir",
                str(tmp_path),
                "--version",
                "v1",
                "--tbd-out",
                str(sidecar),
            ]
        )
    assert rc == 0
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    assert raw == {
        "schema_version": 1,
        "tbd_fixtures": [
            {
                "event": "VCT 2026: EMEA Stage 2",
                "match_id": "731408",
                "scheduled_at": "2026-08-28T10:00:00",
            },
            {
                "event": "VCT 2026: EMEA Stage 2",
                "match_id": "731409",
                "scheduled_at": "2026-08-29T10:00:00",
            },
        ],
    }
    assert sidecar.read_text(encoding="utf-8").endswith("\n")
    assert "2 tbd fixtures recorded" in caplog.text
    events = json.loads(
        (tmp_path / "v1" / "upcoming_fixtures.json").read_text(
            encoding="utf-8"
        )
    )
    assert events["fixtures"] == []


def test_tbd_out_off_season_writes_empty_list(monkeypatch, tmp_path):
    # An off-season run (no URLs) writes an empty tbd_fixtures list.
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig(()))
    sidecar = tmp_path / "v1" / "tbd_fixtures.json"
    assert (
        sf.main(
            [
                "--output-dir",
                str(tmp_path),
                "--version",
                "v1",
                "--tbd-out",
                str(sidecar),
            ]
        )
        == 0
    )
    assert json.loads(sidecar.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "tbd_fixtures": [],
    }


def test_no_tbd_out_flag_writes_no_sidecar(monkeypatch, tmp_path):
    # Without --tbd-out no sidecar file is created.
    _run_success(monkeypatch, tmp_path)
    assert not (tmp_path / "v1" / "tbd_fixtures.json").exists()


@pytest.mark.parametrize("case", ["failure", "blocked", "robots"])
def test_tbd_sidecar_untouched_on_failure(
    monkeypatch, tmp_path, case
):
    # Any nonzero exit (fetch failure 1, block 5, robots 3) leaves an
    # existing sidecar byte-identical.
    sidecar = tmp_path / "v1" / "tbd_fixtures.json"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text("existing sidecar\n", encoding="utf-8")
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig([EVENT_URL]))
    _patch_sleep(monkeypatch)
    if case == "failure":
        broken = "https://www.vlr.gg/999999/broken"
        html_by_url = {
            EVENT_URL: _listing_html("/999999/broken"),
            broken: UPCOMING_HTML,
        }

        def fake_fetch(url, use_cache=True, force_refresh=False):
            """Serve mapped HTML except for the broken match URL.

            Args:
                url: The URL being fetched.
                use_cache: Ignored cache flag forwarded by the driver.
                force_refresh: Ignored force-refresh flag.

            Returns:
                The mapped listing or match HTML string.

            Raises:
                vlr.VlrFetchError: If ``url`` is the broken match URL.
                KeyError: If ``url`` is absent from the test mapping.
            """
            if url == broken:
                raise vlr.VlrFetchError("network down")
            return html_by_url[url]

        monkeypatch.setattr(vlr, "fetch_page", fake_fetch)
    elif case == "blocked":
        def fake_fetch(url, use_cache=True, force_refresh=False):
            """Simulate a vlr.gg rate limit on every fetch.

            Args:
                url: The URL being fetched (unused).
                use_cache: Ignored cache flag forwarded by the driver.
                force_refresh: Ignored force-refresh flag.

            Returns:
                Nothing; always raises.

            Raises:
                vlr.VlrBlockedError: Always, with HTTP 429.
            """
            raise vlr.VlrBlockedError("page: HTTP 429")

        monkeypatch.setattr(vlr, "fetch_page", fake_fetch)
        monkeypatch.setattr(vlr, "reset_block_tracking", lambda: None)
    else:
        def disallow(url, rp=None):
            """Reject every URL as robots.txt-disallowed.

            Args:
                url: The URL being checked (unused).
                rp: The robots parser passed by the driver (unused).

            Returns:
                Nothing; always raises.

            Raises:
                vlr.VlrRobotsError: Always, with "disallowed".
            """
            raise vlr.VlrRobotsError("disallowed")

        monkeypatch.setattr(vlr, "assert_allowed", disallow)
    rc = sf.main(
        [
            "--output-dir",
            str(tmp_path),
            "--version",
            "v1",
            "--tbd-out",
            str(sidecar),
        ]
    )
    assert rc == {"failure": 1, "blocked": 5, "robots": 3}[case]
    assert sidecar.read_text(encoding="utf-8") == "existing sidecar\n"


def test_tbd_sidecar_oserror_returns_1(monkeypatch, tmp_path):
    # An OSError writing the sidecar is logged and returns 1.
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(sf.config, "ACTIVE", _FakeConfig(()))
    sidecar = tmp_path / "v1" / "tbd_fixtures.json"

    def boom(path, run):
        """Fail the sidecar write with an OSError.

        Args:
            path: The sidecar path passed by the driver (unused).
            run: The UpcomingRun passed by the driver (unused).

        Returns:
            Nothing; always raises.

        Raises:
            OSError: Always, with "disk full".
        """
        raise OSError("disk full")

    monkeypatch.setattr(sf, "write_tbd_file", boom)
    assert (
        sf.main(
            [
                "--output-dir",
                str(tmp_path),
                "--version",
                "v1",
                "--tbd-out",
                str(sidecar),
            ]
        )
        == 1
    )


class _FakeScopedConfig:
    """Minimal ``config.ACTIVE`` stand-in exposing scoped cache DBs.

    Args:
        scopes: Mapping of scope name -> object with a ``cache_db`` path.
    """

    def __init__(self, scopes):
        """Store the fake scopes mapping.

        Args:
            scopes: Mapping of scope name to a scope object.

        Returns:
            Nothing; only stores state.
        """
        self.event_scopes = dict(scopes)
        self.fixture_event_urls = ()


def test_parse_args_incremental_requires_scope():
    # --incremental without --scope is a usage error (exit 2), while
    # --scope plus --incremental parses.
    with pytest.raises(SystemExit) as excinfo:
        sf.parse_args(["--incremental"])
    assert excinfo.value.code == 2
    args = sf.parse_args(["--scope", "world", "--incremental"])
    assert args.scope == "world"
    assert args.incremental is True
    assert sf.parse_args([]).incremental is False


def test_unknown_scope_returns_2_before_http(monkeypatch, tmp_path):
    # An unknown --scope logs and returns 2 without fetching robots.txt.
    called = []

    def recording_robots():
        """Record a robots fetch (should never run)."""
        called.append("robots")
        return _permissive_robots()

    monkeypatch.setattr(vlr, "fetch_robots_parser", recording_robots)
    monkeypatch.setattr(
        sf.config,
        "ACTIVE",
        _FakeScopedConfig(
            {"world": type("S", (), {"cache_db": tmp_path / "c.db"})()}
        ),
    )
    rc = sf.main(["--scope", "nope", "--output-dir", str(tmp_path)])
    assert rc == 2
    assert called == []


def test_scope_passes_state_and_mode_and_saves_on_success(
    monkeypatch, tmp_path
):
    # --scope reads the scope's state DB, passes state+mode to the
    # resolver, and writes state updates only on the success path.
    from scraper import cache

    db = tmp_path / "c.sqlite3"
    cache.set_upcoming_state(
        {
            "listing:old": {
                "fingerprint": None,
                "data": {"item_count": 0},
                "fetched_at": "2027-01-11T00:00:00",
            }
        },
        db_path=db,
    )
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(
        sf.config,
        "ACTIVE",
        _FakeScopedConfig({"world": type("S", (), {"cache_db": db})()}),
    )
    seen = {}

    def fake_resolver(event_urls, robots_parser, *, state=None, mode=None):
        """Record state/mode and return one state update.

        Args:
            event_urls: Event URLs passed by the driver.
            robots_parser: Robots parser passed by the driver.
            state: Stored state mapping passed by the driver.
            mode: Fetch mode passed by the driver.

        Returns:
            An UpcomingRun carrying one state update.

        Raises:
            Nothing.
        """
        seen["state"] = dict(state or {})
        seen["mode"] = mode
        return upcoming.UpcomingRun(
            mode=mode or "full",
            state_updates={
                "match:1": {
                    "fingerprint": "fp",
                    "data": "not_upcoming",
                    "fetched_at": "2027-01-11T01:00:00",
                }
            },
        )

    monkeypatch.setattr(sf.upcoming, "get_upcoming_fixtures", fake_resolver)
    out = tmp_path / "up.json"
    rc = sf.main(
        [
            "--scope",
            "world",
            "--incremental",
            "--event-url",
            EVENT_URL,
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert seen["mode"] == "incremental"
    assert "listing:old" in seen["state"]
    assert cache.get_upcoming_state(["match:1"], db_path=db)[
        "match:1"
    ]["data"] == "not_upcoming"


def test_scope_state_not_written_on_failure(monkeypatch, tmp_path):
    # A failed run (blocked) leaves the existing state DB unchanged.
    from scraper import cache

    db = tmp_path / "c.sqlite3"
    cache.set_upcoming_state(
        {
            "listing:old": {
                "fingerprint": None,
                "data": {"item_count": 0},
                "fetched_at": "2027-01-11T00:00:00",
            }
        },
        db_path=db,
    )
    monkeypatch.setattr(vlr, "fetch_robots_parser", _permissive_robots)
    monkeypatch.setattr(vlr, "reset_block_tracking", lambda: None)
    monkeypatch.setattr(
        sf.config,
        "ACTIVE",
        _FakeScopedConfig({"world": type("S", (), {"cache_db": db})()}),
    )

    def blocked_resolver(event_urls, robots_parser, *, state=None, mode=None):
        """Raise a vlr.gg block to exercise the failure path."""
        raise vlr.VlrBlockedError("HTTP 429")

    monkeypatch.setattr(
        sf.upcoming, "get_upcoming_fixtures", blocked_resolver
    )
    rc = sf.main(
        [
            "--scope",
            "world",
            "--incremental",
            "--event-url",
            EVENT_URL,
            "--out",
            str(tmp_path / "up.json"),
        ]
    )
    assert rc == 5
    assert set(cache.get_upcoming_state(db_path=db)) == {"listing:old"}
