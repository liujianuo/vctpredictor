"""Tests for the pure team-page parser and ``vlr.fetch_bytes`` helper."""

from pathlib import Path

import pytest

from scraper import teams, vlr

_FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_parse_team_page_fixture():
    # The real FNATIC fixture parses name, tag and absolute logo URL.
    html = (_FIXTURES / "team_page.html").read_text(encoding="utf-8")
    page = teams.parse_team_page(html)
    assert page.name == "FNATIC"
    assert page.tag == "FNC"
    assert page.logo_url == "https://owcdn.net/img/62a40cc2b5e29.png"


def test_parse_team_page_no_logo_fixture():
    # Placeholder logo and missing tag both yield None.
    html = (_FIXTURES / "team_page_no_logo.html").read_text(
        encoding="utf-8"
    )
    page = teams.parse_team_page(html)
    assert page.name == "FNATIC"
    assert page.tag is None
    assert page.logo_url is None


def test_parse_team_page_without_team_header_raises():
    # A page without .team-header is a parse error.
    with pytest.raises(vlr.VlrParseError):
        teams.parse_team_page("<html><body><p>nothing</p></body></html>")


def test_parse_team_page_without_name_raises():
    # A header without the name element is also a parse error.
    html = (
        "<html><body><div class='team-header'>"
        "<div class='team-header-name'></div></div></body></html>"
    )
    with pytest.raises(vlr.VlrParseError):
        teams.parse_team_page(html)


def test_normalise_logo_url_forms():
    # Protocol-relative, root-relative and absolute URLs are handled;
    # empty and placeholder values return None.
    assert (
        teams.normalise_logo_url("//owcdn.net/img/abc.png")
        == "https://owcdn.net/img/abc.png"
    )
    assert (
        teams.normalise_logo_url("/img/local.png")
        == "https://www.vlr.gg/img/local.png"
    )
    assert (
        teams.normalise_logo_url("https://owcdn.net/img/abc.png")
        == "https://owcdn.net/img/abc.png"
    )
    assert teams.normalise_logo_url("") is None
    assert teams.normalise_logo_url("   ") is None
    assert teams.normalise_logo_url("/img/vlr/tmp/vlr.png") is None
    assert (
        teams.normalise_logo_url("//cdn.example/img/vlr/tmp/x.png")
        is None
    )


def test_team_page_url():
    # Valid ids build the canonical team URL; non-digits raise.
    assert teams.team_page_url("2593") == "https://www.vlr.gg/team/2593/"
    with pytest.raises(ValueError):
        teams.team_page_url("abc")
    with pytest.raises(ValueError):
        teams.team_page_url("")
    with pytest.raises(ValueError):
        teams.team_page_url("12/3")


class _FakeResponse:
    """Minimal requests.Response stand-in for fetch_bytes tests.

    Attributes:
        status_code: The HTTP status code returned.
        content: The buffered body returned by ``.content``.
        headers: The response header mapping.
        chunks: Body chunks yielded by ``iter_content``.
        close_calls: Number of times ``close`` was invoked.
        iter_calls: Number of times ``iter_content`` was invoked.
    """

    def __init__(
        self,
        status_code: int = 200,
        content: bytes = b"",
        headers: dict[str, str] | None = None,
        chunks: list[bytes] | None = None,
    ) -> None:
        """Initialise the fake response.

        Args:
            status_code: The HTTP status code to report.
            content: The buffered body bytes.
            headers: Optional response headers.
            chunks: Optional body chunks for streaming reads.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self.chunks = chunks or []
        self.close_calls = 0
        self.iter_calls = 0

    def raise_for_status(self) -> None:
        """Raise an ``HTTPError`` for 4xx/5xx status codes.

        Returns:
            Nothing for non-error statuses.

        Raises:
            requests.HTTPError: For a 4xx or 5xx status code.
        """
        if self.status_code >= 400:
            raise vlr.requests.HTTPError(
                f"{self.status_code} error"
            )

    def iter_content(self, chunk_size: int = 8192):
        """Yield the configured body chunks in order.

        Args:
            chunk_size: Requested chunk size (ignored by the fake).

        Returns:
            An iterator over the configured ``chunks`` list.

        Raises:
            Nothing.
        """
        self.iter_calls += 1
        yield from self.chunks

    def close(self) -> None:
        """Record that the response was closed.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.close_calls += 1


def test_fetch_bytes_returns_body_and_content_type(monkeypatch):
    # fetch_bytes returns raw bytes plus the response Content-Type and
    # never follows redirects.
    captured = {}
    response = _FakeResponse(
        status_code=200,
        content=b"\x89PNG\r\n\x1a\n",
        headers={"Content-Type": "image/png"},
    )

    def fake_get(url, **kwargs):
        """Capture the request arguments and return the fake response.

        Args:
            url: The requested URL.
            **kwargs: The keyword arguments passed to requests.get.

        Returns:
            The preconfigured fake response.

        Raises:
            Nothing.
        """
        captured["url"] = url
        captured.update(kwargs)
        return response

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    body, content_type = vlr.fetch_bytes("https://owcdn.net/img/a.png")
    assert body == b"\x89PNG\r\n\x1a\n"
    assert content_type == "image/png"
    assert captured["url"] == "https://owcdn.net/img/a.png"
    assert captured["headers"]["User-Agent"] == vlr.USER_AGENT
    assert captured["timeout"] == vlr.REQUEST_TIMEOUT
    assert captured["allow_redirects"] is False
    assert captured["stream"] is False
    assert response.close_calls == 1


def test_fetch_bytes_429_raises_blocked_error(monkeypatch):
    # HTTP 429 is a hard stop via VlrBlockedError.
    response = _FakeResponse(status_code=429)

    def fake_get(url, **kwargs):
        """Return the preconfigured 429 fake response.

        Args:
            url: The requested URL.
            **kwargs: The keyword arguments passed to requests.get.

        Returns:
            The 429 fake response.

        Raises:
            Nothing.
        """
        return response

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    with pytest.raises(vlr.VlrBlockedError):
        vlr.fetch_bytes("https://owcdn.net/img/a.png")
    assert response.close_calls == 1


def test_fetch_bytes_rejects_redirect(monkeypatch):
    # An unfollowed 3xx response (e.g. to an off-host redirect) raises
    # VlrFetchError rather than returning the redirect body.
    response = _FakeResponse(
        status_code=302,
        content=b"",
        headers={"Location": "https://evil.example/x.png"},
    )

    def fake_get(url, **kwargs):
        """Return the preconfigured 302 fake response.

        Args:
            url: The requested URL.
            **kwargs: The keyword arguments passed to requests.get.

        Returns:
            The 302 fake response.

        Raises:
            Nothing.
        """
        assert kwargs["allow_redirects"] is False
        return response

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    with pytest.raises(vlr.VlrFetchError, match="HTTP 302"):
        vlr.fetch_bytes("https://owcdn.net/img/a.png")
    assert response.close_calls == 1


def test_fetch_bytes_rejects_content_length_over_cap(monkeypatch):
    # A declared Content-Length over max_bytes is rejected before any
    # body chunk is read, and the response is closed.
    response = _FakeResponse(
        status_code=200,
        headers={
            "Content-Type": "image/png",
            "Content-Length": "11",
        },
        chunks=[b"12345678901"],
    )
    captured = {}

    def fake_get(url, **kwargs):
        """Capture the request arguments and return the fake response.

        Args:
            url: The requested URL.
            **kwargs: The keyword arguments passed to requests.get.

        Returns:
            The preconfigured fake response.

        Raises:
            Nothing.
        """
        captured.update(kwargs)
        return response

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    with pytest.raises(vlr.VlrFetchError, match="response too large"):
        vlr.fetch_bytes(
            "https://owcdn.net/img/a.png", max_bytes=10
        )
    assert captured["stream"] is True
    assert captured["allow_redirects"] is False
    assert response.iter_calls == 0
    assert response.close_calls == 1


def test_fetch_bytes_rejects_streamed_body_over_cap(monkeypatch):
    # Without Content-Length, streaming stops and raises as soon as the
    # accumulated body exceeds max_bytes; the response is closed.
    response = _FakeResponse(
        status_code=200,
        headers={"Content-Type": "image/png"},
        chunks=[b"1234567890", b"12"],
    )

    def fake_get(url, **kwargs):
        """Return the preconfigured streaming fake response.

        Args:
            url: The requested URL.
            **kwargs: The keyword arguments passed to requests.get.

        Returns:
            The fake response.

        Raises:
            Nothing.
        """
        return response

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    with pytest.raises(vlr.VlrFetchError, match="response too large"):
        vlr.fetch_bytes(
            "https://owcdn.net/img/a.png", max_bytes=10
        )
    assert response.iter_calls == 1
    assert response.close_calls == 1


def test_fetch_bytes_streams_body_under_cap(monkeypatch):
    # A streamed body within max_bytes is returned with its Content-Type
    # and the response is closed.
    response = _FakeResponse(
        status_code=200,
        headers={"Content-Type": "image/png"},
        chunks=[b"1234", b"5678"],
    )

    def fake_get(url, **kwargs):
        """Return the preconfigured streaming fake response.

        Args:
            url: The requested URL.
            **kwargs: The keyword arguments passed to requests.get.

        Returns:
            The fake response.

        Raises:
            Nothing.
        """
        return response

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    body, content_type = vlr.fetch_bytes(
        "https://owcdn.net/img/a.png", max_bytes=10
    )
    assert body == b"12345678"
    assert content_type == "image/png"
    assert response.close_calls == 1


def test_parse_team_roster_gen_g_fixture():
    # The trimmed Gen.G fixture carries 5 untagged starters, a Sub, two
    # Inactive entries, a head coach and a coach, in page order.
    html = (_FIXTURES / "team_page_roster.html").read_text(
        encoding="utf-8"
    )
    entries = teams.parse_team_roster(html)
    assert len(entries) == 10
    assert teams.starter_ids(entries) == [
        "60576", "34974", "9196", "31827", "4462",
    ]
    by_id = {entry.player_id: entry for entry in entries}
    assert by_id["60576"].alias == "Ray"
    assert by_id["60576"].role is None
    assert by_id["62291"].role == "sub"
    assert by_id["51099"].role == "inactive"
    assert by_id["48925"].role == "inactive"
    assert by_id["4562"].role == "head coach"
    assert by_id["21792"].role == "coach"


def test_parse_team_roster_empty_mibr_fixture():
    # The trimmed MIBR fixture has no starters: Inactive + staff only.
    html = (_FIXTURES / "team_page_roster_empty.html").read_text(
        encoding="utf-8"
    )
    entries = teams.parse_team_roster(html)
    assert [entry.player_id for entry in entries] == [
        "7603", "61419", "255",
    ]
    assert [entry.role for entry in entries] == [
        "inactive", "manager", "assistant coach",
    ]
    assert teams.starter_ids(entries) == []


def test_parse_team_roster_dedupes_and_skips_missing_href():
    # A duplicate player id keeps the first entry; an entry with no
    # numeric /player/<id> link is skipped; an empty role tag is None.
    html = (
        "<div class='team-roster-item'>"
        "<a href='/player/101/first'>"
        "<div class='team-roster-item-name-alias'>First</div></a></div>"
        "<div class='team-roster-item'>"
        "<a href='/player/101/dup'>"
        "<div class='team-roster-item-name-alias'>Dup</div></a></div>"
        "<div class='team-roster-item'>"
        "<a href='/player/notdigits'>"
        "<div class='team-roster-item-name-alias'>Bad</div></a></div>"
        "<div class='team-roster-item'>"
        "<span>no link</span></div>"
        "<div class='team-roster-item'>"
        "<a href='/player/202/second'>"
        "<div class='team-roster-item-name-alias'>Second</div>"
        "<div class='team-roster-item-name-role'>  </div></a></div>"
    )
    entries = teams.parse_team_roster(html)
    assert [(e.player_id, e.alias, e.role) for e in entries] == [
        ("101", "First", None),
        ("202", "Second", None),
    ]


def test_parse_team_roster_no_block_returns_empty():
    # A page without any .team-roster-item returns an empty list.
    html = (_FIXTURES / "team_page.html").read_text(encoding="utf-8")
    assert teams.parse_team_roster(html) == []
