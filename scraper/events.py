"""Pure parser for vlr.gg's per-season event hub pages (roadmap P36).

vlr.gg publishes one hub page per VCT season (``/vct-2027``), listing
every event of that season as an ``a.event-item`` card. This module
turns that HTML into :class:`EventCard` records and builds the hub URL
from the policy's template. Both functions are pure: they take strings
and do no I/O, so they can be tested against saved fixtures.

The module deliberately imports only stdlib and ``scraper.vlr`` (for
``BASE_URL``); it imports nothing from ``utils/``, mirroring the pure
parser convention of the rest of ``scraper/``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

from . import vlr

# An event card's href, e.g. "/event/3176/vct-2027-emea-kickoff". Other
# hrefs on the page (team/player links, the canonical /vct link) are
# skipped by the anchored match.
_EVENT_HREF_RE = re.compile(r"^/event/(\d+)/([a-z0-9-]+)/?$")


@dataclass(frozen=True)
class EventCard:
    """One event card parsed from a vlr.gg season hub page.

    Attributes:
        id: The numeric vlr.gg event id.
        slug: The event URL slug, e.g. ``"vct-2027-emea-kickoff"``.
        title: The card title with whitespace normalised to single
            spaces, e.g. ``"VCT 2027: EMEA Kickoff"``.
        status: The lower-cased status label (``"upcoming"``,
            ``"ongoing"`` or ``"completed"``), or ``None`` when the card
            has no status element or an empty one.
    """

    id: int
    slug: str
    title: str
    status: str | None


def _normalise_text(text: str) -> str:
    """Collapse runs of whitespace in ``text`` to single spaces.

    Args:
        text: Raw element text, possibly containing newlines and
            indentation from the page's HTML formatting.

    Returns:
        The whitespace-normalised string with leading and trailing
        whitespace removed.

    Raises:
        Nothing.
    """
    return " ".join(text.split())


def parse_season_event_cards(html: str) -> list[EventCard]:
    """Parse every event card from a vlr.gg season hub page.

    Selects ``a.event-item[href]`` elements, keeps only those whose
    href matches ``/event/<id>/<slug>`` (with an optional trailing
    slash), reads the whitespace-normalised ``.event-item-title`` text
    and the lower-cased ``.event-item-desc-item-status`` text, and
    de-duplicates by event id (the first card for an id wins). Page
    order is preserved. A page with no cards (or no container at all)
    returns an empty list rather than raising.

    Args:
        html: The raw HTML of a season hub page.

    Returns:
        The parsed :class:`EventCard` records in page order, with no
        duplicate ids.

    Raises:
        Nothing expected; a malformed HTML string simply yields the
        cards BeautifulSoup can find (possibly none).
    """
    soup = BeautifulSoup(html, "lxml")
    cards: list[EventCard] = []
    seen: set[int] = set()
    for anchor in soup.select("a.event-item[href]"):
        match = _EVENT_HREF_RE.match(anchor.get("href", ""))
        if match is None:
            continue
        event_id = int(match.group(1))
        if event_id in seen:
            continue
        title_el = anchor.select_one(".event-item-title")
        if title_el is None:
            continue
        title = _normalise_text(title_el.get_text())
        if not title:
            continue
        status_el = anchor.select_one(".event-item-desc-item-status")
        status = None
        if status_el is not None:
            raw_status = _normalise_text(status_el.get_text()).lower()
            if raw_status:
                status = raw_status
        seen.add(event_id)
        cards.append(
            EventCard(
                id=event_id,
                slug=match.group(2),
                title=title,
                status=status,
            )
        )
    return cards


def season_hub_url(template: str, season: int) -> str:
    """Build and validate the season hub URL for ``season``.

    Args:
        template: The hub URL template from the discovery policy,
            containing a ``{season}`` placeholder, e.g.
            ``"https://www.vlr.gg/vct-{season}"``.
        season: The VCT season year to substitute, e.g. ``2027``.

    Returns:
        The formatted absolute vlr.gg URL.

    Raises:
        ValueError: If formatting fails (malformed template) or if the
            formatted URL does not start with ``vlr.BASE_URL + "/"``.
    """
    try:
        url = template.format(season=season)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(
            f"invalid hub url template {template!r}: {exc}"
        ) from exc
    if not url.startswith(vlr.BASE_URL + "/"):
        raise ValueError(
            f"hub url {url!r} does not start with {vlr.BASE_URL + '/'!r}"
        )
    return url
