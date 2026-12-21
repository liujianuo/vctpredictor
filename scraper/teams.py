"""Pure parser for vlr.gg team pages (roadmap P39a).

A team page (``https://www.vlr.gg/team/<id>/``) exposes the team's
display name, optional short tag and logo image URL in its
``.team-header`` block. This module turns that HTML into a
:class:`TeamPage` record and builds/normalises the related URLs. Every
function is pure (no I/O) so it can be tested against saved fixtures.

The module deliberately imports only stdlib and ``scraper.vlr`` (for
:class:`VlrParseError`), mirroring the pure parser convention of the rest
of ``scraper/`` and keeping ``utils/`` dependency-light.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

from .vlr import VlrParseError

BASE_URL = "https://www.vlr.gg"
_DIGITS_RE = re.compile(r"^[0-9]+$")
# VLR renders a generic placeholder image for teams without a logo.
_PLACEHOLDER_LOGO = "/img/vlr/tmp/"


@dataclass(frozen=True)
class TeamPage:
    """The branding fields parsed from one vlr.gg team page.

    Attributes:
        name: The team display name (stripped text of
            ``.team-header-name h1.wf-title``).
        tag: The short team tag (stripped text of
            ``.team-header-name .team-header-tag``), or ``None`` when
            the element is absent or empty.
        logo_url: The absolute logo image URL, or ``None`` when the
            page has no logo image or only VLR's placeholder.
    """

    name: str
    tag: str | None
    logo_url: str | None


def team_page_url(team_id: str) -> str:
    """Build the vlr.gg team page URL for a numeric team id.

    Args:
        team_id: The numeric vlr.gg team id as a string, e.g.
            ``"2593"``.

    Returns:
        The team page URL, e.g. ``"https://www.vlr.gg/team/2593/"``.

    Raises:
        ValueError: If ``team_id`` is not a non-empty string of ASCII
            digits.
    """
    if not isinstance(team_id, str) or not _DIGITS_RE.fullmatch(team_id):
        raise ValueError(f"invalid team id: {team_id!r}")
    return f"{BASE_URL}/team/{team_id}/"


def normalise_logo_url(src: str) -> str | None:
    """Turn a team page's logo ``src`` into an absolute URL.

    Handles the three forms vlr.gg emits: protocol-relative ``//host/...``
    URLs (prefixed with ``https:``), root-relative ``/...`` URLs
    (prefixed with ``https://www.vlr.gg``) and already-absolute
    ``http(s)://`` URLs (returned unchanged). Empty/whitespace values and
    VLR's ``/img/vlr/tmp/`` placeholder return ``None``.

    Args:
        src: The raw ``src`` attribute value from the logo ``img``
            element (may be empty or ``None``).

    Returns:
        An absolute logo URL, or ``None`` for empty or placeholder
        values.

    Raises:
        Nothing; any non-string input is treated as empty.
    """
    if not isinstance(src, str):
        return None
    value = src.strip()
    if not value:
        return None
    if _PLACEHOLDER_LOGO in value:
        return None
    if value.startswith("//"):
        return "https:" + value
    if value.startswith("/"):
        return BASE_URL + value
    return value


def parse_team_page(html: str) -> TeamPage:
    """Parse a vlr.gg team page's header into a :class:`TeamPage`.

    Reads ``.team-header-name h1.wf-title`` (required name),
    ``.team-header-name .team-header-tag`` (optional tag) and
    ``.team-header .team-header-logo img[src]`` (optional logo, passed
    through :func:`normalise_logo_url`).

    Args:
        html: The full team page HTML as a string.

    Returns:
        A :class:`TeamPage` with the stripped name, tag or ``None``,
        and absolute logo URL or ``None``.

    Raises:
        VlrParseError: If the page has no ``.team-header`` element, or
            the team name element is missing or empty.
    """
    soup = BeautifulSoup(html, "lxml")
    header = soup.select_one(".team-header")
    if header is None:
        raise VlrParseError("team page has no .team-header element")
    name_el = header.select_one(".team-header-name h1.wf-title")
    name = name_el.get_text(strip=True) if name_el is not None else ""
    if not name:
        raise VlrParseError(
            "team page has no team name (.team-header-name h1.wf-title)"
        )
    tag_el = header.select_one(".team-header-name .team-header-tag")
    tag = None
    if tag_el is not None:
        tag_text = tag_el.get_text(strip=True)
        tag = tag_text or None
    logo_el = header.select_one(".team-header-logo img[src]")
    logo_url = None
    if logo_el is not None:
        logo_url = normalise_logo_url(logo_el.get("src", ""))
    return TeamPage(name=name, tag=tag, logo_url=logo_url)
