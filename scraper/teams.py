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
_PLAYER_LINK_RE = re.compile(r"/player/([0-9]+)(?:/|$)")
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


@dataclass(frozen=True)
class RosterEntry:
    """One roster entry parsed from a vlr.gg team page (M55a D1).

    Attributes:
        player_id: The numeric vlr.gg player id from the
            ``/player/<id>/`` link.
        alias: The player's in-game alias (stripped text of
            ``.team-roster-item-name-alias``), or an empty string when
            the element is absent or empty.
        role: The lower-cased, stripped role tag text (e.g. ``"sub"``,
            ``"inactive"``, ``"head coach"``), or ``None`` when the
            entry has no role tag or the tag is empty. Entries with
            ``role is None`` are starters.
    """

    player_id: str
    alias: str
    role: str | None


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


def parse_team_roster(html: str) -> list[RosterEntry]:
    """Parse a vlr.gg team page's roster block (M55a D1).

    Walks every ``.team-roster-item`` block in page order. Each entry's
    player id comes from the first ``a[href]`` whose href contains a
    numeric ``/player/<id>`` path (an entry with no such link is
    skipped). The alias is the stripped text of
    ``.team-roster-item-name-alias`` (empty when absent), and the role
    is the stripped, lower-cased text of
    ``.team-roster-item-name-role`` (``None`` when the element is absent
    or its text is empty). Duplicate player ids are de-duplicated with
    the first occurrence winning.

    Args:
        html: The full vlr.gg team page HTML as a string. A page with
            no roster block yields an empty list.

    Returns:
        A list of :class:`RosterEntry` records in page order, one per
        distinct numeric player id.

    Raises:
        Nothing; malformed or missing roster markup yields an empty or
        partial list rather than raising.
    """
    soup = BeautifulSoup(html, "lxml")
    entries: list[RosterEntry] = []
    seen: set[str] = set()
    for item in soup.select(".team-roster-item"):
        player_id = None
        for link in item.select("a[href]"):
            href = link.get("href") or ""
            match = _PLAYER_LINK_RE.search(str(href))
            if match is not None:
                player_id = match.group(1)
                break
        if player_id is None or player_id in seen:
            continue
        seen.add(player_id)
        alias_el = item.select_one(".team-roster-item-name-alias")
        alias = alias_el.get_text(strip=True) if alias_el is not None else ""
        role_el = item.select_one(".team-roster-item-name-role")
        role: str | None = None
        if role_el is not None:
            role_text = role_el.get_text(strip=True)
            role = role_text.lower() or None
        entries.append(
            RosterEntry(player_id=player_id, alias=alias, role=role)
        )
    return entries


def starter_ids(entries: list[RosterEntry]) -> list[str]:
    """Return the starter player ids from parsed roster entries.

    Starters are the entries whose ``role`` is ``None`` (no role tag on
    the vlr.gg team page); entries tagged ``Sub``, ``Inactive`` or any
    staff role are excluded.

    Args:
        entries: The parsed :class:`RosterEntry` list from
            :func:`parse_team_roster`.

    Returns:
        A list of starter player-id strings in the input order. Empty
        when no entry is an untagged starter.

    Raises:
        Nothing.
    """
    return [entry.player_id for entry in entries if entry.role is None]
