"""Tests for the event discovery CLI (roadmap P36).

Every test is offline: an autouse fixture makes ``requests.get`` raise,
and online-mode tests monkeypatch ``vlr.fetch_robots_parser`` and
``vlr.fetch_page`` to return recorded fixture HTML or raise.
"""

import json
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pytest
import requests

from drivers import discover_events as de
from drivers import event_registry as er
from scraper import vlr

_REPO_ROOT = Path(__file__).resolve().parents[1]
_POLICY = _REPO_ROOT / "event_discovery.json"
_HUB_2027 = (
    Path(__file__).parent / "fixtures" / "vlr_season_hub_2027.html"
)
_HUB_EMPTY = (
    Path(__file__).parent / "fixtures" / "vlr_season_hub_empty.html"
)


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    """Forbid real HTTP during every test in this module.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        Nothing; patches ``requests.get`` to raise and clears
        ``GITHUB_STEP_SUMMARY`` so no summary file is touched.

    Raises:
        Nothing.
    """
    def _fail(*args, **kwargs):
        """Raise unconditionally on any attempted HTTP GET.

        Args:
            *args: Positional arguments passed to ``requests.get``.
            **kwargs: Keyword arguments passed to ``requests.get``.

        Returns:
            Never returns.

        Raises:
            AssertionError: Always, reporting attempted network access.
        """
        raise AssertionError("network access attempted in a test")

    monkeypatch.setattr(requests, "get", _fail)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


def _permissive_parser() -> RobotFileParser:
    """Build a robots parser that allows every URL.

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


def _base_args(registry: Path, **extra) -> list[str]:
    """Build the common CLI argv for a discovery run.

    Args:
        registry: Path passed to ``--registry``.
        **extra: Extra CLI flags as keyword names, e.g. ``dry_run=True``
            becomes ``--dry-run``.

    Returns:
        The argument list.

    Raises:
        Nothing.
    """
    argv = ["--policy", str(_POLICY), "--registry", str(registry)]
    if extra.pop("dry_run", False):
        argv.append("--dry-run")
    today = extra.pop("today", None)
    if today is not None:
        argv += ["--today", today]
    for value in extra.pop("hub_html", []):
        argv += ["--hub-html", value]
    summary = extra.pop("summary", None)
    if summary is not None:
        argv += ["--summary", str(summary)]
    assert not extra
    return argv


def _offline_run(
    tmp_path: Path, *, hub_html: str | None = None,
    today: str = "2026-12-19", dry_run: bool = False,
    summary: Path | None = None,
) -> tuple[int, Path]:
    """Run offline discovery against the 2027 (or custom) hub fixture.

    Args:
        tmp_path: The pytest temporary directory.
        hub_html: Optional ``SEASON=PATH`` value; defaults to the 2027
            recorded hub fixture.
        today: Passed to ``--today``.
        dry_run: Whether to pass ``--dry-run``.
        summary: Optional ``--summary`` path.

    Returns:
        A ``(exit_code, registry_path)`` tuple.

    Raises:
        Nothing.
    """
    registry = tmp_path / "tracked_events.json"
    value = hub_html or f"2027={_HUB_2027}"
    argv = _base_args(
        registry, hub_html=[value], today=today,
        dry_run=dry_run, summary=summary,
    )
    return de.main(argv), registry


def _install_online(
    monkeypatch, *, html_by_url=None, errors_by_url=None, robots=None,
):
    """Install fake robots/hub fetchers and return the call recorders.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        html_by_url: Mapping URL -> HTML returned by fake ``fetch_page``.
        errors_by_url: Mapping URL -> exception raised by fake
            ``fetch_page``.
        robots: The parser returned by fake ``fetch_robots_parser``;
            defaults to a permissive parser.

    Returns:
        A dict with ``fetches`` (list of fetched URLs), ``robots``
        (list of call markers) and ``sleeps`` (list of delay values).

    Raises:
        Nothing.
    """
    html_by_url = html_by_url or {}
    errors_by_url = errors_by_url or {}
    record = {"fetches": [], "robots": [], "sleeps": []}
    parser = robots if robots is not None else _permissive_parser()

    def fake_robots():
        """Return the configured fake robots parser.

        Args:
            Nothing.

        Returns:
            The configured :class:`RobotFileParser`.

        Raises:
            Nothing.
        """
        record["robots"].append(1)
        return parser

    def fake_fetch(url, use_cache=True, force_refresh=False, **kwargs):
        """Return configured HTML or raise the configured error.

        Args:
            url: The URL being fetched.
            use_cache: Cache flag (recorded callers always pass False).
            force_refresh: Force-refresh flag (ignored).
            **kwargs: Any extra keyword arguments (ignored).

        Returns:
            The configured HTML string for ``url``.

        Raises:
            Exception: The configured exception for ``url``, if any.
        """
        record["fetches"].append(url)
        if url in errors_by_url:
            raise errors_by_url[url]
        return html_by_url.get(url, "")

    monkeypatch.setattr(vlr, "fetch_robots_parser", fake_robots)
    monkeypatch.setattr(vlr, "fetch_page", fake_fetch)
    return record


def test_offline_writes_expected_registry_and_is_idempotent(tmp_path):
    # Offline discovery writes pinned + 7 discovered events; a rerun
    # leaves the bytes unchanged; --dry-run writes nothing.
    summary = tmp_path / "summary.md"
    code, registry = _offline_run(tmp_path, summary=summary)
    assert code == 0
    events = er.load_registry(registry)
    ids = [event.id for event in events]
    assert ids == [
        2863, 2976, 3161, 3162, 3163, 3176, 3178, 3181, 3182,
    ]
    first = registry.read_bytes()
    code2, _ = _offline_run(tmp_path, summary=summary)
    assert code2 == 0
    assert registry.read_bytes() == first
    summary_text = summary.read_text(encoding="utf-8")
    assert "Seasons scanned: 2027" in summary_text
    assert "Tracked events: 9" in summary_text
    assert "3192 VCT 2027: Pacific Cups 1" in summary_text
    assert "3193 VCT 2027: Pacific Cups 2" in summary_text

    dry_registry = tmp_path / "dry.json"
    argv = _base_args(
        dry_registry,
        hub_html=[f"2027={_HUB_2027}"],
        today="2026-12-19",
        dry_run=True,
    )
    assert de.main(argv) == 0
    assert not dry_registry.exists()


def test_online_two_seasons_robot_fetch_hub_fetches_and_sleep(
    monkeypatch, tmp_path
):
    # Online with two seasons: one robots fetch, two hub fetches, one
    # sleep between them.
    hub = _HUB_2027.read_text(encoding="utf-8")
    urls = {
        "https://www.vlr.gg/vct-2027": hub,
        "https://www.vlr.gg/vct-2028": hub,
    }
    record = _install_online(monkeypatch, html_by_url=urls)
    sleeps = []
    registry = tmp_path / "tracked.json"
    code = de.main(
        _base_args(registry, today="2027-03-01"), sleep=sleeps.append
    )
    assert code == 0
    assert len(record["robots"]) == 1
    assert record["fetches"] == [
        "https://www.vlr.gg/vct-2027",
        "https://www.vlr.gg/vct-2028",
    ]
    assert sleeps == [vlr.POLITE_DELAY_SECONDS]


def test_online_second_season_fetch_error_is_fail_soft(
    monkeypatch, tmp_path
):
    # A 404 on the second season logs a warning, still exits 0, and
    # merges the first season's events.
    hub = _HUB_2027.read_text(encoding="utf-8")
    record = _install_online(
        monkeypatch,
        html_by_url={"https://www.vlr.gg/vct-2027": hub},
        errors_by_url={
            "https://www.vlr.gg/vct-2028": vlr.VlrFetchError("404"),
        },
    )
    registry = tmp_path / "tracked.json"
    sleeps = []
    code = de.main(
        _base_args(registry, today="2027-03-01"), sleep=sleeps.append
    )
    assert code == 0
    assert len(record["fetches"]) == 2
    ids = {event.id for event in er.load_registry(registry)}
    assert {3176, 2863, 2976} <= ids


def test_online_blocked_on_first_hub_returns_5_without_write(
    monkeypatch, tmp_path
):
    # A block on the first hub exits 5 immediately, writes nothing and
    # fetches no further season.
    record = _install_online(
        monkeypatch,
        errors_by_url={
            "https://www.vlr.gg/vct-2027": vlr.VlrBlockedError("429"),
        },
    )
    registry = tmp_path / "tracked.json"
    sleeps = []
    code = de.main(
        _base_args(registry, today="2027-03-01"), sleep=sleeps.append
    )
    assert code == 5
    assert not registry.exists()
    assert record["fetches"] == ["https://www.vlr.gg/vct-2027"]
    assert sleeps == []


def test_online_robots_fetch_error_returns_2(monkeypatch, tmp_path):
    # A robots.txt fetch failure is a hard stop with exit 2.
    def fake_robots():
        """Raise a robots fetch error.

        Args:
            Nothing.

        Returns:
            Never returns.

        Raises:
            vlr.VlrFetchError: Always.
        """
        raise vlr.VlrFetchError("timeout")

    monkeypatch.setattr(vlr, "fetch_robots_parser", fake_robots)
    registry = tmp_path / "tracked.json"
    code = de.main(_base_args(registry, today="2026-12-19"))
    assert code == 2
    assert not registry.exists()


def test_online_disallowed_hub_returns_3_after_processing_others(
    monkeypatch, tmp_path
):
    # A robots-disallowed hub is remembered, other seasons still
    # process, and the run exits 3 at the end.
    robots = RobotFileParser()
    robots.parse(
        ["User-agent: *", "Disallow: /vct-2027"]
    )
    hub = _HUB_2027.read_text(encoding="utf-8")
    record = _install_online(
        monkeypatch,
        html_by_url={"https://www.vlr.gg/vct-2028": hub},
        robots=robots,
    )
    registry = tmp_path / "tracked.json"
    sleeps = []
    code = de.main(
        _base_args(registry, today="2027-03-01"), sleep=sleeps.append
    )
    assert code == 3
    assert record["fetches"] == ["https://www.vlr.gg/vct-2028"]


def test_empty_hub_keeps_pinned_and_previous_events(tmp_path):
    # An empty hub logs a warning, exits 0, and leaves the registry as
    # pinned plus previously tracked events only.
    registry = tmp_path / "tracked.json"
    previous = er.TrackedEvent(
        id=999,
        slug="previous-event",
        name="Previous Event",
        region="emea",
        kind="regional",
        season=2027,
        status="upcoming",
        source="discovered",
    )
    er.write_registry_if_changed(registry, [previous])
    code = de.main(
        _base_args(
            registry,
            hub_html=[f"2027={_HUB_EMPTY}"],
            today="2026-12-19",
        )
    )
    assert code == 0
    ids = {event.id for event in er.load_registry(registry)}
    assert ids == {2863, 2976, 999}


def test_invalid_policy_and_invalid_registry_return_2(tmp_path):
    # Both an invalid policy and an invalid registry exit 2.
    bad_policy = tmp_path / "policy.json"
    bad_policy.write_text("{}", encoding="utf-8")
    registry = tmp_path / "tracked.json"
    code = de.main(
        [
            "--policy",
            str(bad_policy),
            "--registry",
            str(registry),
            "--hub-html",
            f"2027={_HUB_2027}",
            "--today",
            "2026-12-19",
        ]
    )
    assert code == 2
    assert not registry.exists()

    bad_registry = tmp_path / "bad_registry.json"
    bad_registry.write_text("{not json", encoding="utf-8")
    code2 = de.main(
        [
            "--policy",
            str(_POLICY),
            "--registry",
            str(bad_registry),
            "--hub-html",
            f"2027={_HUB_2027}",
            "--today",
            "2026-12-19",
        ]
    )
    assert code2 == 2


def test_today_selects_seasons(monkeypatch, tmp_path):
    # --today 2026-12-19 scans only 2027; --today 2027-03-01 scans 2027
    # and 2028.
    hub = _HUB_2027.read_text(encoding="utf-8")
    record = _install_online(
        monkeypatch,
        html_by_url={
            "https://www.vlr.gg/vct-2027": hub,
            "https://www.vlr.gg/vct-2028": hub,
        },
    )
    sleeps = []
    registry = tmp_path / "a.json"
    assert de.main(
        _base_args(registry, today="2026-12-19"), sleep=sleeps.append
    ) == 0
    assert record["fetches"] == ["https://www.vlr.gg/vct-2027"]
    assert sleeps == []

    record["fetches"].clear()
    sleeps.clear()
    registry_b = tmp_path / "b.json"
    assert de.main(
        _base_args(registry_b, today="2027-03-01"), sleep=sleeps.append
    ) == 0
    assert record["fetches"] == [
        "https://www.vlr.gg/vct-2027",
        "https://www.vlr.gg/vct-2028",
    ]
    assert sleeps == [vlr.POLITE_DELAY_SECONDS]


def test_missing_region_map_entry_returns_2_without_write(tmp_path):
    # A policy whose region_map omits a captured value exits 2 and
    # leaves existing registry bytes unchanged.
    code, registry = _offline_run(tmp_path)
    assert code == 0
    before = registry.read_bytes()

    policy = json.loads(_POLICY.read_text(encoding="utf-8"))
    del policy["rules"][0]["region_map"]["China"]
    bad_policy = tmp_path / "policy.json"
    bad_policy.write_text(json.dumps(policy), encoding="utf-8")

    code2 = de.main(
        [
            "--policy",
            str(bad_policy),
            "--registry",
            str(registry),
            "--hub-html",
            f"2027={_HUB_2027}",
            "--today",
            "2026-12-19",
        ]
    )
    assert code2 == 2
    assert registry.read_bytes() == before
