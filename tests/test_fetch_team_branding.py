"""Tests for the fail-soft team-branding driver (all local/fake I/O)."""

import hashlib
import json
import logging
from datetime import datetime
from io import BytesIO
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pytest
from PIL import Image

from drivers import fetch_team_branding as ftb
from scraper import vlr

_FIXED_NOW = datetime(2026, 12, 20, 12, 0, 0)


def _allow_all_parser() -> RobotFileParser:
    """Build an allow-all RobotFileParser for fake robots seams.

    Returns:
        A parsed, empty :class:`RobotFileParser`.

    Raises:
        Nothing.
    """
    parser = RobotFileParser()
    parser.parse([])
    return parser


def _team_url(team_id: str) -> str:
    """Return the vlr.gg team page URL for a team id.

    Args:
        team_id: The numeric team id string.

    Returns:
        The canonical team page URL.

    Raises:
        Nothing.
    """
    return f"https://www.vlr.gg/team/{team_id}/"


def _team_html(
    name: str = "Alpha",
    tag: str | None = "ALP",
    logo_src: str | None = "//owcdn.net/logo.png",
) -> str:
    """Build minimal team-page HTML matching the real VLR header DOM.

    Args:
        name: The team display name.
        tag: The team tag, or ``None`` to omit the tag element.
        logo_src: The logo ``src`` value, or ``None`` to omit the img.

    Returns:
        An HTML string with a ``.team-header`` block.

    Raises:
        Nothing.
    """
    tag_html = (
        f'<h2 class="wf-title team-header-tag">{tag}</h2>'
        if tag is not None
        else ""
    )
    logo_html = (
        f'<img alt="logo" src="{logo_src}"/>'
        if logo_src is not None
        else ""
    )
    return (
        "<html><body><div class='team-header'>"
        "<div class='team-header-logo'>"
        f"{logo_html}</div>"
        "<div class='team-header-name'>"
        f'<h1 class="wf-title">{name}</h1>{tag_html}'
        "</div></div></body></html>"
    )


def _make_png(
    width: int = 64,
    height: int = 64,
    left: tuple[int, int, int, int] = (255, 0, 0, 255),
    right: tuple[int, int, int, int] | None = None,
) -> bytes:
    """Generate a small RGBA PNG in memory with Pillow.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.
        left: RGBA fill colour for the left half/image.
        right: Optional RGBA fill colour for the right half.

    Returns:
        The encoded PNG bytes.

    Raises:
        Nothing.
    """
    image = Image.new("RGBA", (width, height), left)
    if right is not None:
        image.paste(right, (width // 2, 0, width, height))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _write_json(path: Path, payload: object) -> None:
    """Write a JSON payload to ``path``, creating parent directories.

    Args:
        path: The destination file path.
        payload: The JSON-serialisable value to write.

    Returns:
        Nothing.

    Raises:
        OSError: If the parent directory or file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_upcoming_fixtures(
    output_dir: Path, ids: list[str], version: str = "world"
) -> None:
    """Write an upcoming_fixtures.json covering the given team ids.

    Args:
        output_dir: The parent output directory.
        ids: Team ids to place into fixture records.
        version: The dataset version subdirectory.

    Returns:
        Nothing.

    Raises:
        OSError: If the file cannot be written.
    """
    fixtures = []
    for index in range(0, len(ids), 2):
        team_a = ids[index]
        team_b = ids[index + 1] if index + 1 < len(ids) else ids[index]
        fixtures.append(
            {
                "match_id": str(index),
                "team_a_id": team_a,
                "team_b_id": team_b,
            }
        )
    _write_json(
        output_dir / version / "upcoming_fixtures.json",
        {"fixtures": fixtures},
    )


def _entry(
    status: str,
    attempts: int = 1,
    last_attempt_at: str = "2026-12-01T00:00:00",
    **overrides: object,
) -> dict:
    """Build a minimal artifact team entry for tests.

    Args:
        status: The entry status (``ok``/``no_logo``/``failed``).
        attempts: The previous attempt count.
        last_attempt_at: The previous attempt timestamp string.
        **overrides: Extra fields to merge into the entry.

    Returns:
        The entry dictionary.

    Raises:
        Nothing.
    """
    entry = {
        "attempts": attempts,
        "chromatic_fraction": None,
        "last_attempt_at": last_attempt_at,
        "last_error": None,
        "logo_path": None,
        "logo_sha256": None,
        "logo_source_url": None,
        "name": "Old",
        "primary": None,
        "secondary": None,
        "status": status,
        "tag": "OLD",
    }
    entry.update(overrides)
    return entry


class _FakeNetwork:
    """Injectable fake network seams that record calls and sleeps.

    Attributes:
        pages: Mapping of page URL to HTML string or exception.
        images: Mapping of image URL to ``(bytes, content_type)`` or
            exception.
        robots_parser: Parser returned by :meth:`robots` (defaults to
            allow-all).
        robots_error: Exception raised by :meth:`robots`, if any.
        events: Recorded ``("robots",)``, ``("page", url)``,
            ``("image", url)`` and ``("sleep", seconds)`` tuples.
        page_calls: Page URLs fetched, in order.
        image_calls: Image URLs fetched, in order.
        image_max_bytes: ``max_bytes`` values passed to image fetches,
            in order.
        sleeps: Sleep durations, in order.
        robots_calls: Number of robots calls.
    """

    def __init__(
        self,
        pages: dict[str, object] | None = None,
        images: dict[str, object] | None = None,
        robots_parser: RobotFileParser | None = None,
        robots_error: Exception | None = None,
    ) -> None:
        """Initialise the fake network with canned responses.

        Args:
            pages: Page URL -> HTML or exception mapping.
            images: Image URL -> response tuple or exception mapping.
            robots_parser: Parser to return; ``None`` means allow-all.
            robots_error: Exception to raise from robots instead.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.pages = pages or {}
        self.images = images or {}
        self.robots_parser = robots_parser
        self.robots_error = robots_error
        self.events: list[tuple] = []
        self.page_calls: list[str] = []
        self.image_calls: list[str] = []
        self.image_max_bytes: list[int | None] = []
        self.sleeps: list[float] = []
        self.robots_calls = 0

    def robots(self) -> RobotFileParser:
        """Serve the configured robots parser or raise the error.

        Returns:
            The configured :class:`RobotFileParser`.

        Raises:
            Exception: The configured ``robots_error`` when set.
        """
        self.robots_calls += 1
        self.events.append(("robots",))
        if self.robots_error is not None:
            raise self.robots_error
        if self.robots_parser is not None:
            return self.robots_parser
        return _allow_all_parser()

    def fetch_page(self, url: str) -> str:
        """Return the configured page HTML or raise.

        Args:
            url: The page URL requested.

        Returns:
            The configured HTML string.

        Raises:
            Exception: The configured exception, or VlrFetchError for
                an unmapped URL.
        """
        self.events.append(("page", url))
        self.page_calls.append(url)
        value = self.pages.get(url)
        if value is None:
            raise vlr.VlrFetchError(f"HTTP 404 for {url}")
        if isinstance(value, BaseException):
            raise value
        return str(value)

    def fetch_bytes(
        self, url: str, max_bytes: int | None = None
    ) -> tuple[bytes, str]:
        """Return the configured image bytes/content-type or raise.

        Args:
            url: The image URL requested.
            max_bytes: The size cap passed by the driver (recorded for
                assertions; not enforced by the fake).

        Returns:
            The configured ``(body, content_type)`` tuple.

        Raises:
            Exception: The configured exception, or VlrFetchError for
                an unmapped URL.
        """
        self.events.append(("image", url))
        self.image_calls.append(url)
        self.image_max_bytes.append(max_bytes)
        value = self.images.get(url)
        if value is None:
            raise vlr.VlrFetchError(f"HTTP 404 for {url}")
        if isinstance(value, BaseException):
            raise value
        return value

    def sleep(self, seconds: float) -> None:
        """Record a sleep call without actually sleeping.

        Args:
            seconds: The requested sleep duration.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.events.append(("sleep", seconds))
        self.sleeps.append(seconds)


def _run_driver(
    tmp_path: Path,
    net: _FakeNetwork,
    ids: list[str] | None = None,
    **overrides: object,
) -> int:
    """Run the branding driver with fake seams against ``tmp_path``.

    Args:
        tmp_path: The pytest temporary directory.
        net: The fake network seams.
        ids: When given, writes an upcoming_fixtures.json with these
            team ids before the run.
        **overrides: Additional keyword arguments for
            :func:`run_branding`.

    Returns:
        The driver exit code.

    Raises:
        Nothing; :func:`run_branding` converts expected failures.
    """
    data_dir = tmp_path / "data"
    if ids is not None:
        _write_upcoming_fixtures(data_dir, ids)
    kwargs = {
        "output_dir": data_dir,
        "version": "world",
        "site_version": "v1",
        "logo_dir": tmp_path / "web" / "public" / "logos",
        "now": lambda: _FIXED_NOW,
        "fetch_page": net.fetch_page,
        "fetch_bytes": net.fetch_bytes,
        "robots": net.robots,
        "sleep": net.sleep,
    }
    kwargs.update(overrides)
    return ftb.run_branding(**kwargs)


def _artifact_path(tmp_path: Path) -> Path:
    """Return the branding artifact path under ``tmp_path``.

    Args:
        tmp_path: The pytest temporary directory.

    Returns:
        ``tmp_path/data/v1/team_branding.json``.

    Raises:
        Nothing.
    """
    return tmp_path / "data" / "v1" / "team_branding.json"


def _logo_dir(tmp_path: Path) -> Path:
    """Return the logo directory path under ``tmp_path``.

    Args:
        tmp_path: The pytest temporary directory.

    Returns:
        ``tmp_path/web/public/logos``.

    Raises:
        Nothing.
    """
    return tmp_path / "web" / "public" / "logos"


def test_id_collection_priority_order_digits_dedup_and_tolerance(
    tmp_path,
):
    # Priority order is upcoming fixtures, results archive, predictions;
    # within each group ids sort ascending by integer, digits-only and
    # duplicates keep their first position; missing/garbled tolerated.
    out = tmp_path / "data"
    _write_json(
        out / "world" / "upcoming_fixtures.json",
        {
            "fixtures": [
                {"team_a_id": "300", "team_b_id": "100"},
                {"team_a_id": "300", "team_b_id": "TBD"},
                {"team_a_id": "abc", "team_b_id": "0100"},
            ]
        },
    )
    _write_json(
        out / "v1" / "results_archive.json",
        {
            "matches": [
                {"team1_id": "200", "team2_id": "300"},
                {"team1_id": "050", "team2_id": "TBD"},
            ]
        },
    )
    _write_json(
        out / "v1" / "predictions.json",
        {
            "fixtures": [
                {
                    "team_a": {"id": "400"},
                    "team_b": {"id": "TBD"},
                }
            ],
            "results": [
                {"team_a": {"id": "100"}, "team_b": {"id": "600"}}
            ],
        },
    )
    assert ftb._collect_team_ids(out, "world", "v1") == [
        "0100",
        "100",
        "300",
        "050",
        "200",
        "400",
        "600",
    ]
    # A garbled results archive is skipped without failing the other
    # sources.
    (out / "v1" / "results_archive.json").write_text(
        "{not json", encoding="utf-8"
    )
    assert ftb._collect_team_ids(out, "world", "v1") == [
        "0100",
        "100",
        "300",
        "400",
        "600",
    ]
    # Missing sources are skipped.
    out2 = tmp_path / "missing"
    assert ftb._collect_team_ids(out2, "world", "v1") == []


def test_eligibility_new_missing_retry_and_attempts(tmp_path):
    # New teams fetch; ok with PNG skips; ok without PNG fetches;
    # failed/no_logo retry only after retry-after-days; attempts grow.
    net = _FakeNetwork()
    logo_dir = _logo_dir(tmp_path)
    logo_dir.mkdir(parents=True, exist_ok=True)
    (logo_dir / "1002.png").write_bytes(_make_png())
    teams = {
        "1002": _entry("ok", attempts=3),
        "1003": _entry("ok", attempts=2),
        "1004": _entry(
            "failed", attempts=1,
            last_attempt_at="2026-12-11T12:00:00",
        ),
        "1005": _entry(
            "failed", attempts=1,
            last_attempt_at="2026-12-15T12:00:00",
        ),
        "1006": _entry(
            "no_logo", attempts=1,
            last_attempt_at="2026-12-10T12:00:00",
        ),
        "1007": _entry(
            "no_logo", attempts=1,
            last_attempt_at="2026-12-16T12:00:00",
        ),
    }
    _write_json(
        _artifact_path(tmp_path),
        {"schema_version": 1, "teams": teams},
    )
    ids = ["1001", "1002", "1003", "1004", "1005", "1006", "1007"]
    for team_id in ids:
        url = _team_url(team_id)
        logo_url = f"https://owcdn.net/{team_id}.png"
        net.pages[url] = _team_html(
            name=f"Team {team_id}", logo_src=logo_url
        )
        net.images[logo_url] = (
            _make_png(left=(255, 0, 0, 255)),
            "image/png",
        )
    rc = _run_driver(tmp_path, net, ids)
    assert rc == 0
    expected_pages = [
        _team_url("1001"),
        _team_url("1003"),
        _team_url("1004"),
        _team_url("1006"),
    ]
    assert net.page_calls == expected_pages
    assert net.image_max_bytes == [ftb.MAX_IMAGE_BYTES] * 4
    data = json.loads(
        _artifact_path(tmp_path).read_text(encoding="utf-8")
    )
    teams_out = data["teams"]
    assert teams_out["1001"]["attempts"] == 1
    assert teams_out["1001"]["status"] == "ok"
    assert teams_out["1002"]["attempts"] == 3
    assert teams_out["1003"]["attempts"] == 3
    assert teams_out["1004"]["attempts"] == 2
    assert teams_out["1005"]["attempts"] == 1
    assert teams_out["1005"]["status"] == "failed"
    assert teams_out["1006"]["attempts"] == 2
    assert teams_out["1007"]["attempts"] == 1
    assert teams_out["1007"]["status"] == "no_logo"


def test_max_teams_caps_and_defers_rest(tmp_path, caplog):
    # Only the first max_teams eligible teams are fetched; the rest are
    # deferred and logged in the summary.
    caplog.set_level(logging.INFO)
    net = _FakeNetwork()
    ids = ["2001", "2002", "2003"]
    for team_id in ids:
        logo_url = f"https://owcdn.net/{team_id}.png"
        net.pages[_team_url(team_id)] = _team_html(
            name=f"Team {team_id}", logo_src=logo_url
        )
        net.images[logo_url] = (_make_png(), "image/png")
    rc = _run_driver(tmp_path, net, ids, max_teams=2)
    assert rc == 0
    assert net.page_calls == [_team_url("2001"), _team_url("2002")]
    data = json.loads(
        _artifact_path(tmp_path).read_text(encoding="utf-8")
    )
    assert set(data["teams"]) == {"2001", "2002"}
    assert (
        caplog.records[-1].getMessage()
        == "branding: considered=3 fetched=2 ok=2 no_logo=0 "
        "failed=0 deferred=1"
    )


def test_success_path_writes_png_and_artifact_entry(tmp_path, caplog):
    # A successful fetch writes a 64x64 RGBA PNG, sha256, extracted
    # colours and attempt metadata, and logs the exact summary line.
    caplog.set_level(logging.INFO)
    net = _FakeNetwork()
    logo_url = "https://owcdn.net/logo.png"
    net.pages[_team_url("2593")] = _team_html(
        name="FNATIC", tag="FNC", logo_src="//owcdn.net/logo.png"
    )
    png = _make_png(left=(255, 0, 0, 255), right=(0, 0, 255, 255))
    net.images[logo_url] = (png, "image/png")
    rc = _run_driver(
        tmp_path,
        net,
        ["2593"],
        now=lambda: datetime(2026, 12, 20, 23, 10, 4),
    )
    assert rc == 0
    png_path = _logo_dir(tmp_path) / "2593.png"
    assert png_path.is_file()
    with Image.open(png_path) as image:
        assert image.size == (64, 64)
        assert image.mode == "RGBA"
    data = json.loads(
        _artifact_path(tmp_path).read_text(encoding="utf-8")
    )
    assert data["schema_version"] == 1
    entry = data["teams"]["2593"]
    assert entry == {
        "attempts": 1,
        "chromatic_fraction": 1.0,
        "last_attempt_at": "2026-12-20T23:10:04",
        "last_error": None,
        "logo_path": "logos/2593.png",
        "logo_sha256": hashlib.sha256(
            png_path.read_bytes()
        ).hexdigest(),
        "logo_source_url": logo_url,
        "name": "FNATIC",
        "primary": "#ff0000",
        "secondary": "#0000ff",
        "status": "ok",
        "tag": "FNC",
    }
    assert (
        caplog.records[-1].getMessage()
        == "branding: considered=1 fetched=1 ok=1 no_logo=0 "
        "failed=0 deferred=0"
    )


def test_non_square_tiny_and_large_images_normalise_to_64(tmp_path):
    # Non-square, tiny and large source images all produce 64x64 RGBA.
    net = _FakeNetwork()
    sizes = {"11": (100, 40), "12": (8, 8), "13": (300, 300)}
    ids = list(sizes)
    for team_id, (width, height) in sizes.items():
        logo_url = f"https://owcdn.net/{team_id}.png"
        net.pages[_team_url(team_id)] = _team_html(
            name=f"Team {team_id}", logo_src=logo_url
        )
        net.images[logo_url] = (
            _make_png(width=width, height=height),
            "image/png",
        )
    rc = _run_driver(tmp_path, net, ids)
    assert rc == 0
    for team_id in ids:
        png_path = _logo_dir(tmp_path) / f"{team_id}.png"
        with Image.open(png_path) as image:
            assert image.size == (64, 64)
            assert image.mode == "RGBA"
    with Image.open(_logo_dir(tmp_path) / "12.png") as image:
        assert image.getpixel((0, 0))[3] == 0


def test_no_logo_page_marks_no_logo_and_skips_image(tmp_path):
    # A placeholder logo page records no_logo and makes no image request.
    net = _FakeNetwork()
    net.pages[_team_url("21")] = _team_html(
        name="NoLogo", tag=None, logo_src="/img/vlr/tmp/vlr.png"
    )
    rc = _run_driver(tmp_path, net, ["21"])
    assert rc == 0
    assert net.image_calls == []
    entry = json.loads(
        _artifact_path(tmp_path).read_text(encoding="utf-8")
    )["teams"]["21"]
    assert entry["status"] == "no_logo"
    assert entry["name"] == "NoLogo"
    assert entry["tag"] is None
    assert entry["attempts"] == 1
    assert entry["last_error"] is None
    assert entry["logo_path"] is None
    assert entry["logo_sha256"] is None
    assert entry["logo_source_url"] is None
    assert entry["primary"] is None
    assert entry["secondary"] is None
    assert entry["chromatic_fraction"] is None
    assert not (_logo_dir(tmp_path) / "21.png").exists()


@pytest.mark.parametrize(
    "image_value, expected_prefix",
    [
        (
            (b"not an image", "text/plain"),
            "image: content type text/plain",
        ),
        ((b"not an image", "image/png"), "image:"),
        ((b"<svg/>", "image/svg+xml"), "image: content type image/svg+xml"),
        (
            (b"x" * (1024 * 1024 + 1), "image/png"),
            "image: too large",
        ),
        (vlr.VlrFetchError("HTTP 500"), "image: HTTP 500"),
    ],
)
def test_image_errors_mark_failed_and_run_continues(
    tmp_path, caplog, image_value, expected_prefix
):
    # Image validation/download errors mark that team failed while the
    # next team still succeeds; the run exits 0.
    caplog.set_level(logging.INFO)
    net = _FakeNetwork()
    bad_logo = "https://owcdn.net/bad.png"
    good_logo = "https://owcdn.net/good.png"
    net.pages[_team_url("31")] = _team_html(
        name="Bad", tag="BAD", logo_src=bad_logo
    )
    net.pages[_team_url("32")] = _team_html(
        name="Good", tag="GD", logo_src=good_logo
    )
    net.images[bad_logo] = image_value
    net.images[good_logo] = (_make_png(), "image/png")
    rc = _run_driver(tmp_path, net, ["31", "32"])
    assert rc == 0
    teams_out = json.loads(
        _artifact_path(tmp_path).read_text(encoding="utf-8")
    )["teams"]
    bad = teams_out["31"]
    assert bad["status"] == "failed"
    assert bad["last_error"].startswith(expected_prefix)
    assert bad["name"] == "Bad"
    assert bad["tag"] == "BAD"
    assert bad["logo_source_url"] == bad_logo
    assert bad["primary"] is None
    assert bad["secondary"] is None
    assert bad["chromatic_fraction"] is None
    assert bad["logo_path"] is None
    assert teams_out["32"]["status"] == "ok"
    assert (_logo_dir(tmp_path) / "32.png").is_file()
    assert not (_logo_dir(tmp_path) / "31.png").exists()
    assert (
        caplog.records[-1].getMessage()
        == "branding: considered=2 fetched=2 ok=1 no_logo=0 "
        "failed=1 deferred=0"
    )


def test_robots_fetch_failure_exits_zero_without_requests(tmp_path):
    # A robots.txt fetch failure skips all network work and exits 0.
    net = _FakeNetwork(
        robots_error=vlr.VlrFetchError("robots unavailable")
    )
    net.pages[_team_url("41")] = _team_html(
        logo_src="https://owcdn.net/41.png"
    )
    net.images["https://owcdn.net/41.png"] = (
        _make_png(),
        "image/png",
    )
    rc = _run_driver(tmp_path, net, ["41"])
    assert rc == 0
    assert net.robots_calls == 1
    assert net.page_calls == []
    assert net.image_calls == []


def test_disallowed_team_url_marks_failed_robots(tmp_path):
    # A URL disallowed by robots.txt marks that team failed with
    # last_error "robots" and no page request is made for it.
    parser = RobotFileParser()
    parser.parse(["User-agent: *", "Disallow: /team/1002/"])
    net = _FakeNetwork(robots_parser=parser)
    for team_id in ("1001", "1002"):
        logo_url = f"https://owcdn.net/{team_id}.png"
        net.pages[_team_url(team_id)] = _team_html(
            name=f"Team {team_id}", logo_src=logo_url
        )
        net.images[logo_url] = (_make_png(), "image/png")
    rc = _run_driver(tmp_path, net, ["1001", "1002"])
    assert rc == 0
    assert net.page_calls == [_team_url("1001")]
    assert net.image_calls == ["https://owcdn.net/1001.png"]
    teams_out = json.loads(
        _artifact_path(tmp_path).read_text(encoding="utf-8")
    )["teams"]
    blocked = teams_out["1002"]
    assert blocked["status"] == "failed"
    assert blocked["last_error"] == "robots"
    assert blocked["attempts"] == 1
    assert blocked["name"] is None
    assert blocked["tag"] is None
    assert blocked["logo_source_url"] is None
    assert teams_out["1001"]["status"] == "ok"


def test_blocked_on_second_team_exits_5_and_keeps_progress(tmp_path):
    # VlrBlockedError stops immediately, keeps team 1, drops the
    # blocked team, makes no further requests and exits 5.
    net = _FakeNetwork()
    net.pages[_team_url("3001")] = _team_html(
        name="One", logo_src="https://owcdn.net/3001.png"
    )
    net.pages[_team_url("3002")] = vlr.VlrBlockedError("HTTP 429")
    net.pages[_team_url("3003")] = _team_html(
        name="Three", logo_src="https://owcdn.net/3003.png"
    )
    net.images["https://owcdn.net/3001.png"] = (
        _make_png(),
        "image/png",
    )
    rc = _run_driver(tmp_path, net, ["3001", "3002", "3003"])
    assert rc == 5
    assert net.page_calls == [_team_url("3001"), _team_url("3002")]
    assert net.image_calls == ["https://owcdn.net/3001.png"]
    teams_out = json.loads(
        _artifact_path(tmp_path).read_text(encoding="utf-8")
    )["teams"]
    assert set(teams_out) == {"3001"}
    assert teams_out["3001"]["status"] == "ok"


def test_sleep_before_every_request_except_first(tmp_path):
    # Sleep is called with --delay between every request (pages and
    # images alike), but not before the first request of the run.
    net = _FakeNetwork()
    ids = ["51", "52"]
    for team_id in ids:
        logo_url = f"https://owcdn.net/{team_id}.png"
        net.pages[_team_url(team_id)] = _team_html(
            name=f"Team {team_id}", logo_src=logo_url
        )
        net.images[logo_url] = (_make_png(), "image/png")
    rc = _run_driver(tmp_path, net, ids, delay=1.5)
    assert rc == 0
    assert net.sleeps == [1.5, 1.5, 1.5]
    non_robot_events = [
        event for event in net.events if event[0] != "robots"
    ]
    assert non_robot_events == [
        ("page", _team_url("51")),
        ("sleep", 1.5),
        ("image", "https://owcdn.net/51.png"),
        ("sleep", 1.5),
        ("page", _team_url("52")),
        ("sleep", 1.5),
        ("image", "https://owcdn.net/52.png"),
    ]


@pytest.mark.parametrize(
    "artifact_text",
    [
        "{not json",
        '{"schema_version": 2, "teams": {}}\n',
        '{"schema_version": 1, "teams": []}\n',
        '{"schema_version": 1}\n',
        '{"schema_version": 1, "teams": {"../x": {}}}\n',
        '{"schema_version": 1, "teams": {"abc": {}}}\n',
    ],
)
def test_invalid_existing_artifact_exits_2_untouched(
    tmp_path, artifact_text
):
    # Invalid existing artifacts exit 2, keep bytes unchanged and make
    # zero network requests.
    artifact = _artifact_path(tmp_path)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(artifact_text, encoding="utf-8")
    before = artifact.read_bytes()
    net = _FakeNetwork()
    net.pages[_team_url("61")] = _team_html(
        logo_src="https://owcdn.net/61.png"
    )
    net.images["https://owcdn.net/61.png"] = (
        _make_png(),
        "image/png",
    )
    rc = _run_driver(tmp_path, net, ["61"])
    assert rc == 2
    assert artifact.read_bytes() == before
    assert net.events == []


def test_second_run_makes_zero_requests_and_no_changes(tmp_path, caplog):
    # A no-op second run makes zero requests and leaves artifact bytes
    # and mtime unchanged, logging fetched=0.
    net = _FakeNetwork()
    net.pages[_team_url("71")] = _team_html(
        name="One", logo_src="https://owcdn.net/71.png"
    )
    net.images["https://owcdn.net/71.png"] = (
        _make_png(),
        "image/png",
    )
    assert _run_driver(tmp_path, net, ["71"]) == 0
    artifact = _artifact_path(tmp_path)
    before_bytes = artifact.read_bytes()
    before_mtime = artifact.stat().st_mtime_ns
    caplog.set_level(logging.INFO)
    caplog.clear()
    net2 = _FakeNetwork()
    rc = _run_driver(tmp_path, net2)
    assert rc == 0
    assert net2.events == []
    assert artifact.read_bytes() == before_bytes
    assert artifact.stat().st_mtime_ns == before_mtime
    assert (
        caplog.records[-1].getMessage()
        == "branding: considered=1 fetched=0 ok=0 no_logo=0 "
        "failed=0 deferred=0"
    )


def test_offline_and_reextract_make_zero_requests(tmp_path):
    # --offline makes zero requests; --offline --reextract restores
    # edited colours from the committed PNG without any network call.
    net = _FakeNetwork()
    net.pages[_team_url("81")] = _team_html(
        name="Re", logo_src="https://owcdn.net/81.png"
    )
    net.images["https://owcdn.net/81.png"] = (
        _make_png(
            left=(255, 0, 0, 255), right=(0, 0, 255, 255)
        ),
        "image/png",
    )
    assert _run_driver(tmp_path, net, ["81"]) == 0
    artifact = _artifact_path(tmp_path)

    net_offline = _FakeNetwork()
    rc = _run_driver(tmp_path, net_offline, offline=True)
    assert rc == 0
    assert net_offline.events == []

    data = json.loads(artifact.read_text(encoding="utf-8"))
    data["teams"]["81"]["primary"] = "#123456"
    data["teams"]["81"]["secondary"] = None
    data["teams"]["81"]["chromatic_fraction"] = 0.0
    _write_json(artifact, data)

    net_reextract = _FakeNetwork()
    rc = _run_driver(
        tmp_path, net_reextract, offline=True, reextract=True
    )
    assert rc == 0
    assert net_reextract.events == []
    restored = json.loads(artifact.read_text(encoding="utf-8"))
    entry = restored["teams"]["81"]
    assert entry["primary"] == "#ff0000"
    assert entry["secondary"] == "#0000ff"
    assert entry["chromatic_fraction"] == 1.0
    assert entry["attempts"] == 1
    assert entry["status"] == "ok"


def test_artifact_json_layout_is_deterministic(tmp_path):
    # The artifact is sorted-key, indent-2 JSON with a trailing newline.
    net = _FakeNetwork()
    ids = ["91", "92"]
    for team_id in ids:
        logo_url = f"https://owcdn.net/{team_id}.png"
        net.pages[_team_url(team_id)] = _team_html(
            name=f"Team {team_id}", logo_src=logo_url
        )
        net.images[logo_url] = (_make_png(), "image/png")
    assert _run_driver(tmp_path, net, ids) == 0
    text = _artifact_path(tmp_path).read_text(encoding="utf-8")
    assert text.endswith("\n")
    parsed = json.loads(text)
    expected = (
        json.dumps(
            parsed,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    )
    assert text == expected
    assert list(parsed) == ["schema_version", "teams"]


@pytest.mark.parametrize(
    "logo_url",
    [
        "http://owcdn.net/logo.png",
        "https://evil.example/logo.png",
        "data:image/png;base64,AAAA",
    ],
)
def test_disallowed_logo_url_marks_failed_without_request(
    tmp_path, caplog, logo_url
):
    # Finding 1: only allowlisted HTTPS hosts are fetched; anything else
    # fails with "image: disallowed url", makes zero image requests and
    # spends no image sleep.
    caplog.set_level(logging.INFO)
    net = _FakeNetwork()
    net.pages[_team_url("101")] = _team_html(
        name="Bad", tag="BAD", logo_src=logo_url
    )
    rc = _run_driver(tmp_path, net, ["101"], delay=2.0)
    assert rc == 0
    assert net.page_calls == [_team_url("101")]
    assert net.image_calls == []
    assert net.sleeps == []
    entry = json.loads(
        _artifact_path(tmp_path).read_text(encoding="utf-8")
    )["teams"]["101"]
    assert entry["status"] == "failed"
    assert entry["last_error"] == "image: disallowed url"
    assert entry["logo_source_url"] == logo_url
    assert entry["name"] == "Bad"
    assert entry["tag"] == "BAD"
    assert entry["attempts"] == 1
    assert entry["primary"] is None
    assert entry["chromatic_fraction"] is None
    assert (
        caplog.records[-1].getMessage()
        == "branding: considered=1 fetched=1 ok=0 no_logo=0 "
        "failed=1 deferred=0"
    )


def test_decompression_bomb_warning_band_marks_failed(
    tmp_path, monkeypatch
):
    # Finding 3: an image between 1x and 2x MAX_IMAGE_PIXELS (where
    # Pillow only warns) is rejected as an image failure.
    monkeypatch.setattr(ftb.Image, "MAX_IMAGE_PIXELS", 100)
    net = _FakeNetwork()
    logo_url = "https://owcdn.net/pixels.png"
    net.pages[_team_url("102")] = _team_html(
        name="Pixels", tag="PIX", logo_src=logo_url
    )
    net.images[logo_url] = (
        _make_png(width=15, height=10),
        "image/png",
    )
    rc = _run_driver(tmp_path, net, ["102"])
    assert rc == 0
    entry = json.loads(
        _artifact_path(tmp_path).read_text(encoding="utf-8")
    )["teams"]["102"]
    assert entry["status"] == "failed"
    assert entry["last_error"].startswith("image:")
    assert entry["logo_source_url"] == logo_url
    assert entry["logo_path"] is None
    assert not (_logo_dir(tmp_path) / "102.png").exists()


def test_parse_args_defaults_and_validation():
    # CLI defaults match D9 and negative numeric flags exit 2.
    args = ftb.parse_args([])
    assert args.version == "world"
    assert args.site_version == "v1"
    assert args.output_dir == "data"
    assert args.max_teams == 60
    assert args.retry_after_days == 7.0
    assert args.delay == 2.0
    assert args.offline is False
    assert args.reextract is False
    assert args.now is None
    parsed = ftb.parse_args(["--now", "2026-12-20T23:10:04"])
    assert parsed.now == datetime(2026, 12, 20, 23, 10, 4)
    for bad in (
        ["--max-teams", "-1"],
        ["--delay", "-1"],
        ["--retry-after-days", "-0.5"],
    ):
        with pytest.raises(SystemExit) as exc:
            ftb.parse_args(bad)
        assert exc.value.code == 2
