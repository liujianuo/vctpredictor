"""Tests for the pure team-page parser and ``vlr.fetch_bytes`` helper."""

from pathlib import Path
from types import SimpleNamespace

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


def test_fetch_bytes_returns_body_and_content_type(monkeypatch):
    # fetch_bytes returns raw bytes plus the response Content-Type.
    captured = {}

    def fake_get(url, headers=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["timeout"] = timeout
        return SimpleNamespace(
            status_code=200,
            content=b"\x89PNG\r\n\x1a\n",
            headers={"Content-Type": "image/png"},
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    body, content_type = vlr.fetch_bytes("https://owcdn.net/img/a.png")
    assert body == b"\x89PNG\r\n\x1a\n"
    assert content_type == "image/png"
    assert captured["url"] == "https://owcdn.net/img/a.png"
    assert captured["headers"]["User-Agent"] == vlr.USER_AGENT
    assert captured["timeout"] == vlr.REQUEST_TIMEOUT


def test_fetch_bytes_429_raises_blocked_error(monkeypatch):
    # HTTP 429 is a hard stop via VlrBlockedError.
    def fake_get(url, headers=None, timeout=None):
        return SimpleNamespace(
            status_code=429,
            content=b"",
            headers={},
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    with pytest.raises(vlr.VlrBlockedError):
        vlr.fetch_bytes("https://owcdn.net/img/a.png")
