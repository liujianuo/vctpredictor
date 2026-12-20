"""Tests for the pure vlr.gg season hub parser (roadmap P36).

All tests run offline against the recorded hub fixture in
``tests/fixtures/vlr_season_hub_2027.html`` (a byte-for-byte copy of
the page fetched on 2026-12-19) and small inline HTML snippets.
"""

from pathlib import Path

import pytest

from scraper import events, vlr

FIXTURES = Path(__file__).parent / "fixtures"


def _hub_html() -> str:
    """Read the recorded 2027 season hub fixture.

    Args:
        Nothing.

    Returns:
        The fixture HTML as a string.

    Raises:
        OSError: If the fixture file cannot be read.
    """
    return (FIXTURES / "vlr_season_hub_2027.html").read_text(
        encoding="utf-8"
    )


def test_parses_expected_event_ids():
    # The 2027 hub fixture lists the four Kickoff events, both Masters,
    # Champions and the two Pacific Cups.
    cards = events.parse_season_event_cards(_hub_html())
    ids = {card.id for card in cards}
    expected = {
        3176, 3178, 3181, 3182, 3161, 3162, 3163, 3192, 3193,
    }
    assert expected <= ids
    assert len(cards) > 30


def test_emea_kickoff_card_fields():
    # Card 3176 carries the normalised title, slug and lower status.
    cards = events.parse_season_event_cards(_hub_html())
    card = next(c for c in cards if c.id == 3176)
    assert card.title == "VCT 2027: EMEA Kickoff"
    assert card.slug == "vct-2027-emea-kickoff"
    assert card.status == "upcoming"


def test_no_duplicate_ids():
    # The parsed page never yields the same event id twice.
    cards = events.parse_season_event_cards(_hub_html())
    ids = [card.id for card in cards]
    assert len(ids) == len(set(ids))


def test_empty_hub_fixture_returns_empty_list():
    # An off-season page with a container but no cards is valid and
    # yields an empty list.
    html = (FIXTURES / "vlr_season_hub_empty.html").read_text(
        encoding="utf-8"
    )
    assert events.parse_season_event_cards(html) == []


def test_inline_bad_cards_are_skipped():
    # A non-event href and an empty title are skipped; a valid card
    # survives and the first duplicate wins.
    html = (
        "<html><body>"
        '<a class="event-item" href="/team/123/foo">'
        '<div class="event-item-title">Team</div></a>'
        '<a class="event-item" href="/event/99/no-title">'
        '<div class="event-item-title">   </div></a>'
        '<a class="event-item" href="/event/42/first-slug">'
        '<div class="event-item-title">  First   Event </div>'
        '<div class="event-item-desc-item-status"> Ongoing </div></a>'
        '<a class="event-item" href="/event/42/second-slug">'
        '<div class="event-item-title">Second Event</div></a>'
        "</body></html>"
    )
    cards = events.parse_season_event_cards(html)
    assert cards == [
        events.EventCard(
            id=42,
            slug="first-slug",
            title="First Event",
            status="ongoing",
        )
    ]


def test_season_hub_url_formats_and_validates():
    # The template is formatted and accepted for a vlr.gg URL.
    url = events.season_hub_url("https://www.vlr.gg/vct-{season}", 2027)
    assert url == vlr.BASE_URL + "/vct-2027"


def test_season_hub_url_rejects_foreign_host_or_bad_template():
    # A non-vlr URL and a malformed template both raise.
    with pytest.raises(ValueError):
        events.season_hub_url("https://example.com/vct-{season}", 2027)
    with pytest.raises(ValueError):
        events.season_hub_url("https://www.vlr.gg/vct-{bad}", 2027)
