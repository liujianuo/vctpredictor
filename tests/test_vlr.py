"""Tests for scraper.vlr against saved HTML fixtures (no live network)."""

import json
import logging
from datetime import datetime
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pytest
from bs4 import BeautifulSoup

from scraper import cache, vlr
from scraper.models import Match, Team, VetoAction

FIXTURES = Path(__file__).parent / "fixtures"

MATCH_HTML = (FIXTURES / "match_page.html").read_text(encoding="utf-8")
UPCOMING_HTML = (FIXTURES / "match_page_upcoming.html").read_text(encoding="utf-8")
EVENT_HTML = (FIXTURES / "event_page.html").read_text(encoding="utf-8")
EVENT_UPCOMING_HTML = (
    FIXTURES / "event_upcoming_listing.html"
).read_text(encoding="utf-8")
CLOSE_HTML = (FIXTURES / "match_page_close.html").read_text(encoding="utf-8")
SINGLE_OT_HTML = (FIXTURES / "match_page_single_ot.html").read_text(encoding="utf-8")

MATCH_URL = "https://www.vlr.gg/712803/fut-esports-vs-natus-vincere-vct-2026-emea-stage-2-w1"
UPCOMING_URL = "https://www.vlr.gg/731400/fut-esports-vs-karmine-corp-vct-2026-emea-stage-2-ubf"
EVENT_URL = "https://www.vlr.gg/event/matches/2976/vct-2026-emea-stage-2/?group=completed"
CLOSE_URL = (
    "https://www.vlr.gg/742478/gen-g-vs-nongshim-redforce-"
    "vct-2026-pacific-stage-2-ubsf"
)
SINGLE_OT_URL = (
    "https://www.vlr.gg/731773/team-liquid-brazil-vs-evil-geniuses-gc-"
    "game-changers-2026-brazil-finals-ubsf"
)


# --------------------------------------------------------------------------
# extract_match_id
# --------------------------------------------------------------------------


def test_extract_match_id_from_urls():
    assert vlr.extract_match_id("https://www.vlr.gg/712803/foo-vs-bar") == "712803"
    assert vlr.extract_match_id("/712803/foo-vs-bar") == "712803"
    assert vlr.extract_match_id("712803") == "712803"


def test_extract_match_id_rejects_non_match_url():
    with pytest.raises(vlr.VlrParseError):
        vlr.extract_match_id("https://www.vlr.gg/event/matches/2976/?group=completed")


# --------------------------------------------------------------------------
# parse_match
# --------------------------------------------------------------------------


INVALID_SCORE_HTML = """
<div class="vm-stats-game">
<div class="vm-stats-game-header">
<div class="team">
<div class="score">13</div>
</div>
<div class="map">
<div><span>Ascent</span></div>
</div>
<div class="team mod-right">
<div class="score mod-win">12</div>
</div>
</div>
</div>
"""


def test_parse_map_invalid_score_raises_vlr_parse_error():
    # 13-12 with a declared winner is an illegal final scoreline
    # (overtime, margin < 2). _parse_map must surface it as a
    # VlrParseError (via the score-validity wrapper), not a raw
    # ValueError.
    game_el = BeautifulSoup(INVALID_SCORE_HTML, "lxml").select_one(".vm-stats-game")
    with pytest.raises(vlr.VlrParseError) as excinfo:
        vlr._parse_map(game_el, Team(name="Team A"), Team(name="Team B"))
    message = str(excinfo.value)
    assert "Ascent" in message
    assert "13" in message
    assert "12" in message


WINNER_MISMATCH_HTML = """
<div class="vm-stats-game">
<div class="vm-stats-game-header">
<div class="team">
<div class="score">2</div>
</div>
<div class="map">
<div><span>Ascent</span></div>
</div>
<div class="team mod-right">
<div class="score">13</div>
</div>
<div class="score mod-win"></div>
</div>
</div>
"""


def test_parse_map_winner_score_mismatch_raises_vlr_parse_error():
    # The .score.mod-win element sits outside any .team div, so the
    # ancestor lookup in _parse_map fails and the parser falls back to
    # team1's name. team2 outscored team1 (2-13), so that fallback
    # label contradicts the final score: it must fail loudly rather
    # than cache a mislabeled winner.
    game_el = BeautifulSoup(WINNER_MISMATCH_HTML, "lxml").select_one(".vm-stats-game")
    with pytest.raises(vlr.VlrParseError) as excinfo:
        vlr._parse_map(game_el, Team(name="Team A"), Team(name="Team B"))
    message = str(excinfo.value)
    assert "Ascent" in message
    assert "Team A" in message
    assert "Team B" in message


MISSING_SCORE_HTML = """
<div class="vm-stats-game">
<div class="vm-stats-game-header">
<div class="team">
<div class="score">-</div>
</div>
<div class="map">
<div><span>Ascent</span></div>
</div>
<div class="team mod-right">
<div class="score">13</div>
</div>
<div class="score mod-win"></div>
</div>
</div>
"""

MISSING_SCORE_WIN_INSIDE_HTML = """
<div class="vm-stats-game">
<div class="vm-stats-game-header">
<div class="team">
<div class="score mod-win">-</div>
</div>
<div class="map">
<div><span>Ascent</span></div>
</div>
<div class="team mod-right">
<div class="score">13</div>
</div>
</div>
</div>
"""


def test_parse_map_missing_score_drops_unverifiable_winner():
    # One score renders as non-numeric text ("-", e.g. a
    # forfeited/awarded map) while a .score.mod-win element is still
    # present. The win element sits outside any .team div here, so the
    # ancestor lookup fails and the fallback would label team1 as the
    # winner — but team2's 13 is the only parsed score, so that label
    # is unverifiable. The parser must drop the winner (None) rather
    # than cache a possibly-wrong label, and must not raise.
    game_el = BeautifulSoup(MISSING_SCORE_HTML, "lxml").select_one(".vm-stats-game")
    result = vlr._parse_map(game_el, Team(name="Team A"), Team(name="Team B"))
    assert result.map_name == "Ascent"
    assert result.team1_score is None
    assert result.team2_score == 13
    assert result.winner is None


def test_parse_map_missing_score_drops_winner_even_when_mod_win_is_positioned():
    # Same missing-score situation, but the .score.mod-win element is
    # correctly positioned inside team1's div (so the ancestor lookup
    # succeeds and names team1). team1's score still failed to parse,
    # so the winner cannot be verified against the final scores and
    # must still be dropped rather than trusted blindly.
    game_el = BeautifulSoup(MISSING_SCORE_WIN_INSIDE_HTML, "lxml").select_one(
        ".vm-stats-game"
    )
    result = vlr._parse_map(game_el, Team(name="Team A"), Team(name="Team B"))
    assert result.team1_score is None
    assert result.team2_score == 13
    assert result.winner is None


def test_parse_match_completed():
    m = vlr.parse_match(MATCH_HTML, MATCH_URL)
    assert m.match_id == "712803"
    assert m.url == MATCH_URL
    assert m.event_name == "VCT 2026: EMEA Stage 2"
    assert m.date == datetime(2026, 7, 15, 11, 0, 0)
    assert m.team1.name == "FUT Esports"
    assert m.team1.team_id == "1184"
    assert m.team2.name == "Natus Vincere"
    assert m.team2.team_id == "4915"
    assert m.team1_score == 0
    assert m.team2_score == 2
    assert m.best_of == "Bo3"
    assert m.status == "completed"
    assert len(m.maps) == 2
    assert m.maps[0].map_name == "Split"
    assert m.maps[0].team1_score == 6
    assert m.maps[0].team2_score == 13
    assert m.maps[0].winner == "Natus Vincere"
    assert m.maps[0].duration == "59:20"
    assert m.maps[1].map_name == "Ascent"
    assert m.maps[1].team1_score == 9
    assert m.maps[1].team2_score == 13
    assert m.maps[1].winner == "Natus Vincere"


def test_parse_match_upcoming():
    m = vlr.parse_match(UPCOMING_HTML, UPCOMING_URL)
    assert m.status == "upcoming"
    assert m.team1_score is None
    assert m.team2_score is None
    assert m.maps == []
    assert m.team1.name == "FUT Esports"
    assert m.team2.name == "Karmine Corp"
    assert m.best_of == "Bo3"
    assert m.event_name == "VCT 2026: EMEA Stage 2"


# match_page_bo5.html carries a Grand Final series label.
def test_parse_match_series_stage_bo5_grand_final():
    m = vlr.parse_match(
        (FIXTURES / "match_page_bo5.html").read_text(encoding="utf-8"),
        "https://www.vlr.gg/742478/x",
    )
    assert m.series_stage == "Playoffs: Grand Final"


# match_page.html carries a Group Stage series label.
def test_parse_match_series_stage_group():
    m = vlr.parse_match(MATCH_HTML, MATCH_URL)
    assert m.series_stage == "Group Stage: Week 1"


# match_page_upcoming.html carries an Upper Final series label.
def test_parse_match_series_stage_upcoming():
    m = vlr.parse_match(UPCOMING_HTML, UPCOMING_URL)
    assert m.series_stage == "Playoffs: Upper Final"


# A missing series element yields series_stage=None.
def test_parse_match_series_stage_missing_is_none():
    soup = BeautifulSoup(MATCH_HTML, "lxml")
    soup.select_one(".match-header-event-series").decompose()
    m = vlr.parse_match(str(soup), MATCH_URL)
    assert m.series_stage is None


# Every match fixture parses a positive integer event_id from its href.
@pytest.mark.parametrize(
    "fixture_name",
    sorted(p.name for p in FIXTURES.glob("match_page*.html")),
)
def test_parse_match_event_id_positive_int(fixture_name):
    html = (FIXTURES / fixture_name).read_text(encoding="utf-8")
    # The t2 placeholder/series-only/bad-map fixtures need the opt-in
    # final-page tolerance (task 156); league fixtures stay strict.
    m = vlr.parse_match(
        html,
        "https://www.vlr.gg/1/x",
        tolerate_final_map_errors="match_page_t2_" in fixture_name,
    )
    assert isinstance(m.event_id, int)
    assert m.event_id > 0


# match_page_bo5.html links to event 2978 (China Stage 2).
def test_parse_match_event_id_bo5_fixture():
    m = vlr.parse_match(
        (FIXTURES / "match_page_bo5.html").read_text(encoding="utf-8"),
        "https://www.vlr.gg/742478/x",
    )
    assert m.event_id == 2978


# An event link without an href yields event_id=None (never an error).
def test_parse_match_event_id_missing_href_is_none():
    soup = BeautifulSoup(MATCH_HTML, "lxml")
    del soup.select_one(".match-header-event")["href"]
    m = vlr.parse_match(str(soup), MATCH_URL)
    assert m.event_id is None


def test_parse_match_rejects_non_match_page():
    with pytest.raises(vlr.VlrParseError):
        vlr.parse_match("<html><body>no match header here</body></html>", "https://www.vlr.gg/1/x")


def test_parse_match_extracts_match_id_from_url_not_html():
    m = vlr.parse_match(MATCH_HTML, "https://www.vlr.gg/999999/some-other-slug")
    assert m.match_id == "999999"


# --------------------------------------------------------------------------
# _parse_veto_note
# --------------------------------------------------------------------------

# The exact (stripped) .match-header-note text from match_page.html:
# a standard Bo3 shape of ban, ban, pick, pick, ban, ban, decider.
VETO_NOTE = (
    "NAVI ban Haven; FUT ban Breeze; NAVI pick Split; FUT pick Ascent; "
    "NAVI ban Lotus; FUT ban Summit; Sunset remains"
)


def test_parse_veto_note_happy_path():
    # The full 7-segment Bo3 veto log parses into 7 VetoActions in
    # order: ban, ban, pick, pick, ban, ban, decider — each with the
    # right team token, action and map, and sequential step_index.
    actions = vlr._parse_veto_note(VETO_NOTE)
    assert len(actions) == 7
    assert [a.step_index for a in actions] == [0, 1, 2, 3, 4, 5, 6]
    assert [(a.team, a.action) for a in actions] == [
        ("NAVI", "ban"),
        ("FUT", "ban"),
        ("NAVI", "pick"),
        ("FUT", "pick"),
        ("NAVI", "ban"),
        ("FUT", "ban"),
        (None, "decider"),
    ]
    assert [a.map_name for a in actions] == [
        "Haven",
        "Breeze",
        "Split",
        "Ascent",
        "Lotus",
        "Summit",
        "Sunset",
    ]
    # Spot-check full equality on the first and last actions.
    assert actions[0] == VetoAction(step_index=0, team="NAVI", action="ban", map_name="Haven")
    assert actions[6] == VetoAction(step_index=6, team=None, action="decider", map_name="Sunset")


def test_parse_veto_note_unrecognized_segment_raises():
    # A segment matching neither the ban/pick nor the decider pattern
    # must fail loudly with the raw segment text in the message, not
    # be silently skipped.
    with pytest.raises(vlr.VlrParseError) as excinfo:
        vlr._parse_veto_note("NAVI ban Haven; NAVI swaps Haven")
    assert "NAVI swaps Haven" in str(excinfo.value)


def test_parse_veto_note_empty_or_whitespace_returns_empty():
    # An empty or all-whitespace note yields no actions rather than
    # raising.
    assert vlr._parse_veto_note("") == []
    assert vlr._parse_veto_note("   ") == []


def test_parse_veto_note_stray_trailing_semicolon_is_dropped():
    # A stray trailing ';' produces an empty final segment which is
    # dropped; the remaining segment still parses with step_index 0.
    actions = vlr._parse_veto_note("NAVI ban Haven;")
    assert actions == [VetoAction(step_index=0, team="NAVI", action="ban", map_name="Haven")]


# --------------------------------------------------------------------------
# parse_match — veto_actions end to end
# --------------------------------------------------------------------------


def test_parse_match_veto_actions_populated():
    # match_page.html carries a real .match-header-note; parse_match
    # must surface it as 7 structured actions on the Match.
    m = vlr.parse_match(MATCH_HTML, MATCH_URL)
    assert len(m.veto_actions) == 7
    assert m.veto_actions[0] == VetoAction(step_index=0, team="NAVI", action="ban", map_name="Haven")
    assert m.veto_actions[2] == VetoAction(step_index=2, team="NAVI", action="pick", map_name="Split")
    assert m.veto_actions[6] == VetoAction(step_index=6, team=None, action="decider", map_name="Sunset")


def test_parse_match_veto_actions_populated_second_fixture():
    # A second real Bo3 fixture (match_page_close.html, GEN vs NS)
    # also renders a note; the parser must populate it too.
    m = vlr.parse_match(CLOSE_HTML, CLOSE_URL)
    assert len(m.veto_actions) == 7
    assert m.veto_actions[0] == VetoAction(step_index=0, team="NS", action="ban", map_name="Lotus")
    assert m.veto_actions[5] == VetoAction(step_index=5, team="GEN", action="ban", map_name="Abyss")
    assert m.veto_actions[6] == VetoAction(step_index=6, team=None, action="decider", map_name="Sunset")


def test_parse_match_veto_actions_empty_when_no_note():
    # match_page_single_ot.html and match_page_upcoming.html have no
    # .match-header-note element; veto_actions must be an empty list,
    # not an error (same convention as unavailable maps/scores).
    m = vlr.parse_match(SINGLE_OT_HTML, SINGLE_OT_URL)
    assert m.veto_actions == []
    m = vlr.parse_match(UPCOMING_HTML, UPCOMING_URL)
    assert m.veto_actions == []


def test_parse_match_unrecognized_veto_note_logs_warning_and_keeps_match(caplog):
    # A note segment matching neither the ban/pick nor the decider
    # pattern must not abort the whole match parse — and therefore
    # must not, via get_matches_from_event's plain loop, discard every
    # other match already parsed from the same event. parse_match
    # catches the VlrParseError, logs a warning, leaves veto_actions
    # empty, and still returns the fully-parsed match.
    html = MATCH_HTML.replace("Sunset remains", "NAVI swaps Haven")
    m = vlr.parse_match(html, MATCH_URL)
    assert m.veto_actions == []
    # The rest of the match is intact: no partial/discarded data.
    assert m.match_id == "712803"
    assert m.team1.name == "FUT Esports"
    assert m.team2.name == "Natus Vincere"
    assert m.team2_score == 2
    assert len(m.maps) == 2
    # The skip is loud, not silent: a warning names the offending
    # segment text.
    assert "unrecognized veto note" in caplog.text
    assert "NAVI swaps Haven" in caplog.text


# --------------------------------------------------------------------------
# M54: multiple header notes (admin note plus veto note)
# --------------------------------------------------------------------------

# The four real veto notes that were previously hidden behind a leading
# admin .match-header-note (matches 642927, 698906, 712828, 724620).
REAL_VETO_NOTES = {
    "642927": (
        "TYL ban Lotus; FPX ban Breeze; TYL pick Bind; FPX pick Pearl; "
        "TYL ban Fracture; FPX ban Haven; Split remains"
    ),
    "698906": (
        "T1 ban Split; DFM ban Breeze; T1 pick Sunset; DFM pick Haven; "
        "T1 ban Lotus; DFM ban Summit; Ascent remains"
    ),
    "712828": (
        "BBL ban Haven; M8 ban Breeze; BBL pick Lotus; M8 pick Ascent; "
        "BBL ban Summit; M8 ban Split; Sunset remains"
    ),
    "724620": (
        "KBG ban Split; TEC ban Lotus; KBG pick Sunset; TEC pick Summit; "
        "KBG ban Haven; TEC ban Breeze; Ascent remains"
    ),
}

# The four real admin notes above, plus the two 2025 pages' admin notes.
REAL_ADMIN_NOTES = [
    "Due to server glitches, Map 2 stats are incomplete.",
    "Map 3 stats are incomplete due to lobby remake.",
    "Map 3 stats are partially unavailable due to external issues.",
    "Map 1 stats are unavailable due to lobby remake.",
    "Map 1 stats unavailable due to lobby remake.",
]

NAVI_FUT_ACTIONS = [
    ("NAVI", "ban", "Haven"),
    ("FUT", "ban", "Breeze"),
    ("NAVI", "pick", "Split"),
    ("FUT", "pick", "Ascent"),
    ("NAVI", "ban", "Lotus"),
    ("FUT", "ban", "Summit"),
    (None, "decider", "Sunset"),
]


def _insert_header_note(html, note_text, after=False):
    """Insert an extra .match-header-note div into match-page HTML.

    Builds the div with the real vlr.gg markup (tabs and newlines) so
    the parser sees the same DOM shape as a page carrying an admin note
    plus a veto note (M54).

    Args:
        html: The match-page HTML string to modify.
        note_text: The stripped note text to place in the new div.
        after: When ``True``, insert the new div after the existing
            veto note's closing ``</div>``; otherwise insert it before
            the existing ``<div class="match-header-note">``.

    Returns:
        The modified HTML string.

    Raises:
        ValueError: If ``html`` does not contain exactly one existing
            note div opener (or, for ``after=True``, exactly one
            expected veto-note closing marker).
    """
    note_div = (
        '<div class="match-header-note">\n\t\t\t'
        + note_text
        + "\t\t</div>\n\t\n\t\t\t"
    )
    opener = '<div class="match-header-note">'
    if html.count(opener) != 1:
        raise ValueError("expected exactly one existing header note")
    if after:
        close = "Sunset remains\t\t</div>"
        if html.count(close) != 1:
            raise ValueError("expected exactly one veto note close")
        return html.replace(close, close + note_div, 1)
    return html.replace(opener, note_div + opener, 1)


def _vlr_records(caplog):
    """Return only the log records emitted by the scraper.vlr logger.

    Args:
        caplog: The pytest caplog fixture.

    Returns:
        A list of ``logging.LogRecord`` objects whose ``name`` is
        ``"scraper.vlr"``.

    Raises:
        Nothing.
    """
    return [r for r in caplog.records if r.name == "scraper.vlr"]


@pytest.mark.parametrize("match_id", sorted(REAL_VETO_NOTES))
def test_parse_veto_note_real_multi_note_match_strings(match_id):
    # M54 12a: each of the four real veto strings that used to sit behind
    # an admin note parses into the standard 7-action Bo3 pattern.
    note = REAL_VETO_NOTES[match_id]
    actions = vlr._parse_veto_note(note)
    assert len(actions) == 7
    assert [a.action for a in actions] == [
        "ban",
        "ban",
        "pick",
        "pick",
        "ban",
        "ban",
        "decider",
    ]
    assert [a.step_index for a in actions] == list(range(7))


def test_parse_veto_note_real_strings_exact_tuples():
    # M54 12a: exact (team, action, map) tuples for 642927 and 724620.
    actions = vlr._parse_veto_note(REAL_VETO_NOTES["642927"])
    assert [(a.team, a.action, a.map_name) for a in actions] == [
        ("TYL", "ban", "Lotus"),
        ("FPX", "ban", "Breeze"),
        ("TYL", "pick", "Bind"),
        ("FPX", "pick", "Pearl"),
        ("TYL", "ban", "Fracture"),
        ("FPX", "ban", "Haven"),
        (None, "decider", "Split"),
    ]
    actions = vlr._parse_veto_note(REAL_VETO_NOTES["724620"])
    assert [(a.team, a.action, a.map_name) for a in actions] == [
        ("KBG", "ban", "Split"),
        ("TEC", "ban", "Lotus"),
        ("KBG", "pick", "Sunset"),
        ("TEC", "pick", "Summit"),
        ("KBG", "ban", "Haven"),
        ("TEC", "ban", "Breeze"),
        (None, "decider", "Ascent"),
    ]


@pytest.mark.parametrize("admin_note", REAL_ADMIN_NOTES)
def test_parse_match_skips_leading_admin_note(caplog, admin_note):
    # M54 12b: an admin note before the veto note is skipped with an INFO
    # log; the seven NAVI/FUT veto actions are still parsed and nothing
    # is logged at WARNING.
    caplog.set_level(logging.INFO, logger="scraper.vlr")
    html = _insert_header_note(MATCH_HTML, admin_note)
    m = vlr.parse_match(html, MATCH_URL)
    assert len(m.veto_actions) == 7
    assert [
        (a.team, a.action, a.map_name) for a in m.veto_actions
    ] == NAVI_FUT_ACTIONS
    records = _vlr_records(caplog)
    assert not [r for r in records if r.levelno >= logging.WARNING]
    infos = [
        r.getMessage() for r in records if r.levelno == logging.INFO
    ]
    assert any(
        "non-veto header note" in msg and admin_note in msg
        for msg in infos
    )


def test_parse_match_ignores_trailing_admin_note(caplog):
    # M54 12c: note order does not matter; an admin note after the veto
    # note still yields the seven veto actions with only an INFO log.
    caplog.set_level(logging.INFO, logger="scraper.vlr")
    admin_note = "Map 3 stats are incomplete due to lobby remake."
    html = _insert_header_note(MATCH_HTML, admin_note, after=True)
    m = vlr.parse_match(html, MATCH_URL)
    assert [
        (a.team, a.action, a.map_name) for a in m.veto_actions
    ] == NAVI_FUT_ACTIONS
    records = _vlr_records(caplog)
    assert not [r for r in records if r.levelno >= logging.WARNING]
    assert any(
        "non-veto header note" in r.getMessage()
        and admin_note in r.getMessage()
        for r in records
    )


def test_parse_match_admin_note_only_yields_empty_actions(caplog):
    # M54 12d: a page whose only header note is an admin note yields no
    # veto actions, logs the note at INFO, and never warns.
    caplog.set_level(logging.INFO, logger="scraper.vlr")
    admin_note = "Map 3 stats are incomplete due to lobby remake."
    html = MATCH_HTML.replace(VETO_NOTE, admin_note)
    m = vlr.parse_match(html, MATCH_URL)
    assert m.veto_actions == []
    records = _vlr_records(caplog)
    assert not [r for r in records if r.levelno >= logging.WARNING]
    assert any(
        "non-veto header note" in r.getMessage()
        and admin_note in r.getMessage()
        for r in records
    )


def test_parse_match_two_veto_notes_warns_and_clears(caplog):
    # M54 12e: two parseable veto notes are ambiguous: empty actions and
    # a WARNING naming the multiple veto notes.
    caplog.set_level(logging.INFO, logger="scraper.vlr")
    html = _insert_header_note(MATCH_HTML, VETO_NOTE)
    m = vlr.parse_match(html, MATCH_URL)
    assert m.veto_actions == []
    assert any(
        r.levelno >= logging.WARNING
        and "veto notes found" in r.getMessage()
        for r in _vlr_records(caplog)
    )


def test_parse_match_admin_plus_unrecognized_veto_note_warns(caplog):
    # M54 12f: an admin note plus an unrecognized veto-like note yields
    # empty actions and the unrecognized-phrasing WARNING.
    caplog.set_level(logging.INFO, logger="scraper.vlr")
    admin_note = "Map 3 stats are incomplete due to lobby remake."
    bad = MATCH_HTML.replace("Sunset remains", "NAVI swaps Haven")
    html = _insert_header_note(bad, admin_note)
    m = vlr.parse_match(html, MATCH_URL)
    assert m.veto_actions == []
    assert any(
        r.levelno >= logging.WARNING
        and "unrecognized veto note phrasing" in r.getMessage()
        for r in _vlr_records(caplog)
    )


def test_parse_match_comma_separated_veto_note_warns(caplog):
    # M54 12g: the veto-like safety net classifies a comma-separated
    # note (no ";") as unrecognized instead of accepting a bad parse.
    caplog.set_level(logging.INFO, logger="scraper.vlr")
    html = MATCH_HTML.replace(
        VETO_NOTE, "NAVI ban Haven, FUT ban Breeze"
    )
    m = vlr.parse_match(html, MATCH_URL)
    assert m.veto_actions == []
    assert any(
        r.levelno >= logging.WARNING
        and "unrecognized veto note phrasing" in r.getMessage()
        for r in _vlr_records(caplog)
    )


def test_select_veto_actions_empty_inputs_log_nothing(caplog):
    # M54 12h: no notes, an empty string, and a whitespace-only note all
    # yield [] and emit no scraper.vlr log records.
    caplog.set_level(logging.DEBUG, logger="scraper.vlr")
    for texts in ([], [""], ["   "]):
        assert vlr._select_veto_actions(texts, "712803", MATCH_URL) == []
    assert _vlr_records(caplog) == []


# --------------------------------------------------------------------------
# parse_event_match_links
# --------------------------------------------------------------------------


def test_parse_event_match_links():
    links = vlr.parse_event_match_links(EVENT_HTML)
    assert len(links) > 10
    assert all(link.startswith("/") for link in links)
    assert all(vlr.extract_match_id(link) for link in links)  # all are match URLs
    assert len(set(links)) == len(links)  # no duplicates


def test_parse_event_match_links_empty():
    assert vlr.parse_event_match_links("<html><body>nothing</body></html>") == []


# --------------------------------------------------------------------------
# fetch_page
# --------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, text, status_code=200):
        self.text = text
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code != 200:
            import requests as _r

            raise _r.exceptions.HTTPError(f"{self.status_code} error")


def test_fetch_page_caches_and_force_refresh(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        assert kwargs["headers"]["User-Agent"]
        return _FakeResponse(f"html-{calls['n']}")

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    assert vlr.fetch_page(MATCH_URL) == "html-1"
    assert vlr.fetch_page(MATCH_URL) == "html-1"  # served from cache
    assert calls["n"] == 1
    assert vlr.fetch_page(MATCH_URL, force_refresh=True) == "html-2"
    assert calls["n"] == 2


def test_fetch_page_raises_vlr_fetch_error_on_http_error(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(
        vlr.requests,
        "get",
        lambda url, **kwargs: _FakeResponse("oops", status_code=404),
    )
    with pytest.raises(vlr.VlrFetchError):
        vlr.fetch_page(MATCH_URL)


def test_fetch_page_raises_vlr_fetch_error_on_network_error(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")

    def boom(url, **kwargs):
        import requests as _r

        raise _r.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(vlr.requests, "get", boom)
    with pytest.raises(vlr.VlrFetchError):
        vlr.fetch_page(MATCH_URL)


# --------------------------------------------------------------------------
# get_match / get_matches_from_event (cache-backed, requests mocked)
# --------------------------------------------------------------------------


def test_get_match_uses_cache_after_first_fetch(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    m1 = vlr.get_match(MATCH_URL)
    m2 = vlr.get_match(MATCH_URL)
    assert m1 == m2
    assert m1.match_id == "712803"
    assert calls["n"] == 1  # second call served entirely from cache


def test_get_matches_from_event(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        if "event/matches" in url:
            return _FakeResponse(EVENT_HTML)
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)

    matches = vlr.get_matches_from_event(EVENT_URL)
    assert len(matches) > 0
    assert all(isinstance(m, Match) for m in matches)
    assert len({m.match_id for m in matches}) == len(matches)  # unique ids
    # 1 event page fetch + 1 fetch per match
    assert calls["n"] == len(matches) + 1

    # Second call: match pages come from cache, but the event listing
    # is re-fetched (D1) so a run never replays a stale listing.
    calls["n"] = 0
    matches2 = vlr.get_matches_from_event(EVENT_URL)
    assert calls["n"] == 1  # just the listing; every match is cached
    assert matches2 == matches


def test_get_matches_from_event_refetches_listing_on_cached_run(
    monkeypatch, tmp_path
):
    # D1: the event listing changes as matches complete, so a cached
    # run must re-fetch it rather than replaying the first run's stale
    # listing. Match pages stay cached. Seed a stale listing that only
    # links match A, pre-cache A, then serve a fresh listing linking A
    # and B. The result must contain both, with exactly two HTTP GETs
    # (the listing and B; A comes from cache), and the cache must now
    # hold the new listing HTML.
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)

    a_url = "https://www.vlr.gg/111111/team-a-vs-team-b"
    old_listing = (
        '<a class="wf-module-item match-item" '
        'href="/111111/team-a-vs-team-b">A</a>'
    )
    new_listing = (
        '<a class="wf-module-item match-item" '
        'href="/111111/team-a-vs-team-b">A</a>'
        '<a class="wf-module-item match-item" '
        'href="/222222/team-c-vs-team-d">B</a>'
    )
    cache.set_cached_page(EVENT_URL, old_listing)
    cache.set_cached_match(vlr.parse_match(MATCH_HTML, a_url))

    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        if "event/matches" in url:
            return _FakeResponse(new_listing)
        if "222222" in url:
            return _FakeResponse(MATCH_HTML)
        raise AssertionError("match A must be served from cache")

    monkeypatch.setattr(vlr.requests, "get", fake_get)

    matches = vlr.get_matches_from_event(EVENT_URL)
    assert {m.match_id for m in matches} == {"111111", "222222"}
    assert calls["n"] == 2  # the listing + B; A is served from cache
    assert cache.get_cached_page(EVENT_URL) == new_listing


# refresh_listing=False serves a cached listing with no HTTP call.
def test_get_matches_from_event_refresh_listing_false_uses_cached_listing(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    a_url = "https://www.vlr.gg/111111/team-a-vs-team-b"
    listing = (
        '<a class="wf-module-item match-item" '
        'href="/111111/team-a-vs-team-b">A</a>'
    )
    cache.set_cached_page(EVENT_URL, listing)
    cache.set_cached_match(vlr.parse_match(MATCH_HTML, a_url))

    def fake_get(url, **kwargs):
        raise AssertionError("no HTTP call expected on a cached listing")

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    matches = vlr.get_matches_from_event(
        EVENT_URL, refresh_listing=False
    )
    assert [m.match_id for m in matches] == ["111111"]


# refresh_listing=False with a listing cache miss fetches exactly once.
def test_get_matches_from_event_refresh_listing_false_fetches_on_miss(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    a_url = "https://www.vlr.gg/111111/team-a-vs-team-b"
    listing = (
        '<a class="wf-module-item match-item" '
        'href="/111111/team-a-vs-team-b">A</a>'
    )
    cache.set_cached_match(vlr.parse_match(MATCH_HTML, a_url))
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        assert "event/matches" in url
        return _FakeResponse(listing)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    matches = vlr.get_matches_from_event(
        EVENT_URL, refresh_listing=False
    )
    assert [m.match_id for m in matches] == ["111111"]
    assert calls["n"] == 1
    assert cache.get_cached_page(EVENT_URL) == listing


# The default still force-refreshes the listing over the cached copy.
def test_get_matches_from_event_default_still_refreshes_listing(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    a_url = "https://www.vlr.gg/111111/team-a-vs-team-b"
    listing = (
        '<a class="wf-module-item match-item" '
        'href="/111111/team-a-vs-team-b">A</a>'
    )
    cache.set_cached_page(EVENT_URL, "<html>stale</html>")
    cache.set_cached_match(vlr.parse_match(MATCH_HTML, a_url))
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        return _FakeResponse(listing)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    vlr.get_matches_from_event(EVENT_URL)
    assert calls["n"] == 1
    assert cache.get_cached_page(EVENT_URL) == listing


# --------------------------------------------------------------------------
# robots.txt (fetch_robots_parser / assert_allowed)
# --------------------------------------------------------------------------

# Synthetic robots.txt body with two Disallow rules (plain text, not an
# HTML fixture file — robots.txt isn't HTML, so it doesn't fit the
# tests/fixtures/*.html convention). URLs under /forums/ or under the
# Stage-1 event's path are disallowed; everything else is default-allowed
# (no matching rule).
ROBOTS_TXT = """\
User-agent: *
Disallow: /forums/
Disallow: /event/matches/2863/
"""


def test_fetch_robots_parser_parses_rules(monkeypatch):
    # The parser must be fed vlr.gg's real robots URL and must apply its
    # rules: a disallowed path returns can_fetch False, an unrelated path
    # returns True (default-allow).
    def fake_get(url, **kwargs):
        assert url == vlr.ROBOTS_URL
        return _FakeResponse(ROBOTS_TXT)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    rp = vlr.fetch_robots_parser()
    assert (
        rp.can_fetch(vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/forums/123/") is False
    )
    assert (
        rp.can_fetch(
            vlr.ROBOTS_USER_AGENT,
            "https://www.vlr.gg/event/matches/2863/vct-2026-emea-stage-1/?group=completed",
        )
        is False
    )
    assert (
        rp.can_fetch(vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/712803/fut-vs-navi")
        is True
    )


def test_fetch_robots_parser_raises_vlr_fetch_error_on_http_error(monkeypatch):
    # A 5xx robots.txt response must surface as VlrFetchError, the same
    # conversion fetch_page applies, so the CLI driver can abort the run
    # on it (4xx statuses are mapped to allow/disallow-all parsers
    # instead, mirroring RobotFileParser.read() — see the tests below).
    monkeypatch.setattr(
        vlr.requests,
        "get",
        lambda url, **kwargs: _FakeResponse("oops", status_code=500),
    )
    with pytest.raises(vlr.VlrFetchError):
        vlr.fetch_robots_parser()


def test_fetch_robots_parser_raises_vlr_fetch_error_on_network_error(monkeypatch):
    def boom(url, **kwargs):
        import requests as _r

        raise _r.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(vlr.requests, "get", boom)
    with pytest.raises(vlr.VlrFetchError):
        vlr.fetch_robots_parser()


def test_assert_allowed_passes_for_allowed_url(monkeypatch):
    # rp=None means assert_allowed fetches robots.txt itself; an allowed
    # URL (no matching rule -> default-allow) must return without raising.
    monkeypatch.setattr(
        vlr.requests, "get", lambda url, **kwargs: _FakeResponse(ROBOTS_TXT)
    )
    vlr.assert_allowed("https://www.vlr.gg/712803/fut-vs-navi")


def test_assert_allowed_raises_vlr_robots_error_for_disallowed_url(monkeypatch):
    # A disallowed URL must raise VlrRobotsError, not silently pass.
    monkeypatch.setattr(
        vlr.requests, "get", lambda url, **kwargs: _FakeResponse(ROBOTS_TXT)
    )
    with pytest.raises(vlr.VlrRobotsError) as excinfo:
        vlr.assert_allowed("https://www.vlr.gg/forums/123/")
    assert "forums" in str(excinfo.value)


def test_assert_allowed_with_provided_parser_does_not_fetch(monkeypatch):
    # The whole point of passing rp in is to avoid re-fetching robots.txt
    # per URL: with a parser supplied, no requests.get call may happen.
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        return _FakeResponse(ROBOTS_TXT)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    rp = vlr.fetch_robots_parser()
    calls["n"] = 0
    vlr.assert_allowed("https://www.vlr.gg/712803/fut-vs-navi", rp=rp)
    assert calls["n"] == 0
    with pytest.raises(vlr.VlrRobotsError):
        vlr.assert_allowed("https://www.vlr.gg/forums/123/", rp=rp)
    assert calls["n"] == 0


def test_fetch_robots_parser_missing_robots_txt_is_allow_all(monkeypatch):
    # A 404 robots.txt (the site simply does not publish one — a normal,
    # common case) must NOT abort a scrape run: by standard robots
    # convention (and urllib.robotparser's own read()) a missing
    # robots.txt means allow-all. fetch_robots_parser returns an empty
    # parser whose can_fetch is True for every URL instead of raising.
    monkeypatch.setattr(
        vlr.requests,
        "get",
        lambda url, **kwargs: _FakeResponse("not found", status_code=404),
    )
    rp = vlr.fetch_robots_parser()
    assert (
        rp.can_fetch(vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/forums/123/") is True
    )
    assert (
        rp.can_fetch(vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/712803/fut-vs-navi")
        is True
    )


def test_fetch_robots_parser_401_is_disallow_all_after_retry(monkeypatch):
    # 401 (the file exists but we may not read it) mirrors
    # RobotFileParser.read()'s disallow-all handling once confirmed on
    # the single retry (round-5 finding 3). It is not a 403/429 block,
    # so the retry still applies to 401.
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        return _FakeResponse("denied", status_code=401)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    rp = vlr.fetch_robots_parser()
    assert calls["n"] == 2
    assert (
        rp.can_fetch(
            vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/712803/fut-vs-navi"
        )
        is False
    )
    assert (
        rp.can_fetch(
            vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/forums/123/"
        )
        is False
    )


@pytest.mark.parametrize("status", [403, 429])
def test_fetch_robots_parser_403_429_raises_blocked_without_retry(
    monkeypatch, status
):
    # M47.1a addendum: a 403 or 429 on robots.txt is a hard stop with
    # no retry — never a disallow-all or allow-all parser that lets the
    # scrape continue against a site that just blocked us.
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        return _FakeResponse("blocked", status_code=status)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    with pytest.raises(vlr.VlrBlockedError):
        vlr.fetch_robots_parser()
    assert calls["n"] == 1


def test_fetch_robots_parser_401_then_429_raises_blocked(monkeypatch):
    # A 401 retry that comes back 429 is still a block: stop at once
    # instead of treating it as a disallow-all parser.
    responses = iter(
        [
            _FakeResponse("denied", status_code=401),
            _FakeResponse("slow down", status_code=429),
        ]
    )

    def fake_get(url, **kwargs):
        return next(responses)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    with pytest.raises(vlr.VlrBlockedError):
        vlr.fetch_robots_parser()


def test_fetch_robots_parser_401_then_200_retries_and_parses(monkeypatch):
    # Round-5 finding 3: a transient 401 on the robots.txt fetch (e.g.
    # a WAF hiccup) must not be accepted as authoritative — the fetch
    # is retried once, and a successful retry parses the real rules
    # instead of returning a disallow-all parser that would block every
    # URL in the run. (Fails on the pre-fix code, which treated the
    # first 401 as final.)
    responses = iter(
        [_FakeResponse("denied", status_code=401), _FakeResponse(ROBOTS_TXT)]
    )

    def fake_get(url, **kwargs):
        return next(responses)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    rp = vlr.fetch_robots_parser()
    # The real rules were parsed on retry: /forums/ is disallowed and
    # an unrelated match path is default-allowed.
    assert (
        rp.can_fetch(vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/forums/123/") is False
    )
    assert (
        rp.can_fetch(vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/712803/fut-vs-navi")
        is True
    )


def test_fetch_robots_parser_confirmed_401_logs_error_status_warning(
    monkeypatch, caplog
):
    # Round-5 finding 3: when the retry confirms a 401, the resulting
    # disallow-all parser must be logged as coming from an HTTP error
    # status, not a published Disallow rule — so an operator can
    # distinguish "the site says no" from "the robots fetch had a
    # hiccup".
    monkeypatch.setattr(
        vlr.requests,
        "get",
        lambda url, **kwargs: _FakeResponse("denied", status_code=401),
    )
    rp = vlr.fetch_robots_parser()
    assert (
        rp.can_fetch(vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/712803/fut-vs-navi")
        is False
    )
    assert "not a published Disallow rule" in caplog.text
    assert "401" in caplog.text


def test_fetch_robots_parser_other_4xx_is_allow_all(monkeypatch):
    # Any other 4xx (410 gone, ...) mirrors read()'s allow-all handling:
    # a missing or gone robots.txt must not abort the run while the
    # event/match pages may still be perfectly fetchable.
    monkeypatch.setattr(
        vlr.requests,
        "get",
        lambda url, **kwargs: _FakeResponse("gone", status_code=410),
    )
    rp = vlr.fetch_robots_parser()
    assert (
        rp.can_fetch(
            vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/712803/fut-vs-navi"
        )
        is True
    )
    assert (
        rp.can_fetch(
            vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/forums/123/"
        )
        is True
    )


def test_fetch_robots_parser_matches_targeted_user_agent(monkeypatch):
    # Robots rules are matched under the explicit bot token
    # (ROBOTS_USER_AGENT), not the browser-spoofing USER_AGENT string:
    # RobotFileParser only matches the token before the first "/", so
    # "Mozilla/5.0 ..." would resolve to "mozilla" and never hit a
    # targeted "User-agent: vct-predictor-scraper" block. A robots.txt
    # with such a block must gate the scraper's token while leaving the
    # wildcard default alone for every other agent.
    ROBOTS_TARGETED = """\
User-agent: *
Disallow: /forums/

User-agent: vct-predictor-scraper
Disallow: /search/
"""
    monkeypatch.setattr(
        vlr.requests, "get", lambda url, **kwargs: _FakeResponse(ROBOTS_TARGETED)
    )
    rp = vlr.fetch_robots_parser()
    # The targeted block applies to our token...
    assert (
        rp.can_fetch(vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/search/auto")
        is False
    )
    # ...while the browser UA string (were it used for matching) would
    # fall through to the wildcard block and be allowed for /search/.
    assert rp.can_fetch(vlr.USER_AGENT, "https://www.vlr.gg/search/auto") is True
    # Unrelated paths stay allowed under our token (default-allow).
    assert (
        rp.can_fetch(vlr.ROBOTS_USER_AGENT, "https://www.vlr.gg/712803/fut-vs-navi")
        is True
    )


def test_get_matches_from_event_skips_robots_disallowed_match(monkeypatch, tmp_path):
    # The per-match robots gate (review finding): the CLI driver checks
    # the event URL up front, but that only covers the listing page —
    # every individual match page fetched afterward must be gated too.
    # A match URL disallowed by robots.txt is skipped without being
    # fetched, while the event's other matches still parse.
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    links = vlr.parse_event_match_links(EVENT_HTML)
    blocked_id = vlr.extract_match_id(links[0])
    rp = RobotFileParser()
    rp.parse(["User-agent: *", f"Disallow: /{blocked_id}/"])
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        if "event/matches" in url:
            return _FakeResponse(EVENT_HTML)
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    robots_skipped = []
    matches = vlr.get_matches_from_event(
        EVENT_URL, robots_parser=rp, robots_skipped=robots_skipped
    )
    assert blocked_id not in {m.match_id for m in matches}
    assert len(matches) == len(links) - 1
    # The skipped URL is reported to the caller (round-5 finding 1) so
    # scrape.main can surface the policy stop in its summary/exit code.
    assert len(robots_skipped) == 1
    assert blocked_id in robots_skipped[0]
    # Event page + one fetch per non-blocked match; the blocked match is
    # never fetched (the gate runs before any network call for it).
    assert calls["n"] == len(matches) + 1


def test_get_matches_from_event_cached_match_served_despite_tighter_robots(
    monkeypatch, tmp_path
):
    # Round-5 finding 4: robots.txt governs *fetching*, not returning
    # data we already have — the per-match robots gate must run after
    # the cache-hit check, not before it. A match fetched and cached
    # under a permissive robots.txt is served from cache on a later run
    # even if robots.txt has since tightened to disallow its path, with
    # zero new HTTP traffic and no skip. (Fails on the pre-fix code,
    # which gated before the cache lookup and dropped the cached match.)
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    links = vlr.parse_event_match_links(EVENT_HTML)
    blocked_id = vlr.extract_match_id(links[0])
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        if "event/matches" in url:
            return _FakeResponse(EVENT_HTML)
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)

    # Run 1: fetch everything under a permissive robots.txt, caching it.
    rp_open = RobotFileParser()
    rp_open.parse([])
    matches1 = vlr.get_matches_from_event(EVENT_URL, robots_parser=rp_open)
    assert len(matches1) == len(links)

    # Run 2: robots.txt now disallows the first match's path. The row
    # is already cached, so it must still be served — every match comes
    # from cache (no match-page HTTP request), only the listing is
    # re-fetched (D1), and nothing is skipped.
    rp_tight = RobotFileParser()
    rp_tight.parse(["User-agent: *", f"Disallow: /{blocked_id}/"])
    calls["n"] = 0
    robots_skipped = []
    matches2 = vlr.get_matches_from_event(
        EVENT_URL, robots_parser=rp_tight, robots_skipped=robots_skipped
    )
    assert calls["n"] == 1  # the listing only; cached matches make no request
    assert len(matches2) == len(links)
    assert robots_skipped == []
    assert matches2 == matches1


def test_get_matches_from_event_skips_single_match_failure(
    monkeypatch, tmp_path, caplog
):
    # One match page failing to fetch must not abort the whole event
    # (review finding): the failure is logged as a warning, that match is
    # skipped, and the rest of the event's matches still parse — so a
    # partial run still counts (and caches) everything that succeeded.
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    links = vlr.parse_event_match_links(EVENT_HTML)
    bad_id = vlr.extract_match_id(links[0])
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        if "event/matches" in url:
            return _FakeResponse(EVENT_HTML)
        if bad_id in url:
            import requests as _r

            raise _r.exceptions.ConnectionError("connection refused")
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    matches = vlr.get_matches_from_event(EVENT_URL)
    assert bad_id not in {m.match_id for m in matches}
    assert len(matches) == len(links) - 1
    assert "connection refused" in caplog.text
    assert bad_id in caplog.text


def test_get_matches_from_event_skips_cached_illegal_score_row(
    monkeypatch, tmp_path, caplog
):
    # Round-2 review finding: the cached fast path called get_match
    # (and get_cached_match) outside the per-match try/except, so a
    # cached row that deserializes to an illegal final score raised
    # IllegalScoreError out of get_matches_from_event, discarding every
    # match already parsed for the event. It must instead be logged and
    # skipped like any other per-match failure, with the event's other
    # matches still parsed.
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    links = vlr.parse_event_match_links(EVENT_HTML)
    bad_id = vlr.extract_match_id(links[0])

    # Seed the cache with a row that deserializes but fails score
    # validity (13-12 with a declared winner is an illegal OT
    # scoreline), which get_cached_match propagates loudly as
    # IllegalScoreError rather than treating as a miss.
    conn = cache.get_connection(tmp_path / "c.sqlite3")
    try:
        conn.execute(
            "INSERT INTO matches (match_id, url, data, cached_at) VALUES (?, ?, ?, ?)",
            (
                bad_id,
                "https://www.vlr.gg/" + bad_id + "/x",
                json.dumps(
                    {
                        "match_id": bad_id,
                        "url": "https://www.vlr.gg/" + bad_id + "/x",
                        "event_name": "Test Event",
                        "date": None,
                        "team1": {"name": "Alpha", "team_id": "1"},
                        "team2": {"name": "Beta", "team_id": "2"},
                        "team1_score": 1,
                        "team2_score": 0,
                        "best_of": "Bo3",
                        "maps": [
                            {
                                "map_name": "Ascent",
                                "team1_score": 13,
                                "team2_score": 12,
                                "winner": "Alpha",
                                "duration": "41:10",
                            }
                        ],
                        "status": "completed",
                    }
                ),
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        if "event/matches" in url:
            return _FakeResponse(EVENT_HTML)
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    matches = vlr.get_matches_from_event(EVENT_URL)
    assert bad_id not in {m.match_id for m in matches}
    assert len(matches) == len(links) - 1
    assert bad_id in caplog.text
    assert "skipping" in caplog.text
    # Event page + one fetch per non-bad match; the bad cached match is
    # skipped without any network call.
    assert calls["n"] == len(matches) + 1


def test_get_matches_from_event_reports_fetch_failures(
    monkeypatch, tmp_path, caplog
):
    # Round-6 finding 1: a per-match fetch/parse failure must be
    # surfaced to the caller (via failed_matches), not just logged —
    # otherwise an event whose matches all fail returns [] with no
    # exception and scrape.main would miscount it as fully ok. The
    # failed URL is appended to the list while the event's other
    # matches still parse.
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    links = vlr.parse_event_match_links(EVENT_HTML)
    bad_id = vlr.extract_match_id(links[0])
    calls = {"n": 0}

    def fake_get(url, **kwargs):
        calls["n"] += 1
        if "event/matches" in url:
            return _FakeResponse(EVENT_HTML)
        if bad_id in url:
            import requests as _r

            raise _r.exceptions.ConnectionError("connection refused")
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    failed_matches = []
    matches = vlr.get_matches_from_event(EVENT_URL, failed_matches=failed_matches)
    assert bad_id not in {m.match_id for m in matches}
    assert len(matches) == len(links) - 1
    assert len(failed_matches) == 1
    assert bad_id in failed_matches[0]
    assert "connection refused" in caplog.text


def test_get_matches_from_event_cached_fast_path_appends_row_directly(
    monkeypatch, tmp_path
):
    # Round-6 finding 3: the cached fast path used to call get_match
    # (re-deriving the match ID and re-querying the cache) after already
    # holding the cached row, doubling cache I/O on the common
    # idempotent-rerun path. It must append the already-fetched row
    # directly, so get_match is never invoked for a cache hit and the
    # cache is read exactly once per match.
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    links = vlr.parse_event_match_links(EVENT_HTML)
    ids = [vlr.extract_match_id(link) for link in links]
    cache_reads = {"n": 0}

    def counting_get_cached(match_id):
        cache_reads["n"] += 1
        return "cached-" + match_id

    monkeypatch.setattr(vlr, "get_cached_match", counting_get_cached)

    def fail_if_called(url, **kwargs):
        raise AssertionError("get_match must not be called for a cache hit")

    monkeypatch.setattr(vlr, "get_match", fail_if_called)

    def fake_get(url, **kwargs):
        if "event/matches" in url:
            return _FakeResponse(EVENT_HTML)
        raise AssertionError("no match-page fetch should happen (all cached)")

    monkeypatch.setattr(vlr.requests, "get", fake_get)

    matches = vlr.get_matches_from_event(EVENT_URL)
    assert matches == ["cached-" + mid for mid in ids]
    assert cache_reads["n"] == len(ids)


# --------------------------------------------------------------------------
# db_path plumbing (M47.1a) — isolated cache per event scope
# --------------------------------------------------------------------------


def test_db_path_isolates_pages_and_matches_from_default(
    monkeypatch, tmp_path
):
    # An explicit db_path writes pages and parsed matches into that DB
    # and leaves the default cache database empty.
    default_db = tmp_path / "default.sqlite3"
    scope_db = tmp_path / "scope.sqlite3"
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", default_db)
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)

    def fake_get(url, **kwargs):
        if "event/matches" in url:
            return _FakeResponse(EVENT_HTML)
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    matches = vlr.get_matches_from_event(EVENT_URL, db_path=scope_db)
    assert matches
    assert cache.get_cached_page(EVENT_URL, db_path=scope_db) is not None
    assert len(cache.list_cached_match_ids(db_path=scope_db)) == len(matches)
    assert cache.list_cached_match_ids(db_path=default_db) == []
    assert cache.get_cached_page(EVENT_URL, db_path=default_db) is None


def test_db_path_second_run_makes_no_match_page_request(monkeypatch, tmp_path):
    # Re-running against the same db_path is cache-only for matches: only
    # the mutable event listing is re-fetched.
    scope_db = tmp_path / "scope.sqlite3"
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    requested = []

    def fake_get(url, **kwargs):
        requested.append(url)
        if "event/matches" in url:
            return _FakeResponse(EVENT_HTML)
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    first = vlr.get_matches_from_event(EVENT_URL, db_path=scope_db)
    assert len(requested) == len(first) + 1

    requested.clear()
    second = vlr.get_matches_from_event(EVENT_URL, db_path=scope_db)
    assert second == first
    assert requested == [EVENT_URL]


def test_db_path_none_uses_default_cache(monkeypatch, tmp_path):
    # Omitting db_path keeps today's behaviour: the default cache is used
    # and the cache calls receive no db_path keyword.
    default_db = tmp_path / "default.sqlite3"
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", default_db)
    monkeypatch.setattr(
        vlr.requests, "get", lambda url, **kwargs: _FakeResponse(MATCH_HTML)
    )
    match = vlr.get_match(MATCH_URL)
    assert match.match_id == "712803"
    assert cache.list_cached_match_ids(db_path=default_db) == ["712803"]
    assert cache.get_cached_page(MATCH_URL, db_path=default_db) == MATCH_HTML


# --------------------------------------------------------------------------
# HTTP 403/429 stop-immediately contract (M47.1a addendum)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("status", [403, 429])
def test_fetch_page_403_429_raises_blocked_error(
    monkeypatch, tmp_path, status
):
    # A 403 or 429 is a hard stop: a distinct VlrBlockedError, not the
    # retryable VlrFetchError.
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(
        vlr.requests,
        "get",
        lambda url, **kwargs: _FakeResponse("blocked", status_code=status),
    )
    with pytest.raises(vlr.VlrBlockedError):
        vlr.fetch_page(MATCH_URL)


def test_get_matches_from_event_403_propagates_and_stops(
    monkeypatch, tmp_path
):
    # A 403 on the first match page propagates out of the per-match
    # isolation (not swallowed as a recoverable failure) and no later
    # match page is requested.
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    listing = (
        '<a class="wf-module-item match-item" '
        'href="/111111/team-a-vs-team-b">A</a>'
        '<a class="wf-module-item match-item" '
        'href="/222222/team-c-vs-team-d">B</a>'
    )
    requested = []

    def fake_get(url, **kwargs):
        requested.append(url)
        if "event/matches" in url:
            return _FakeResponse(listing)
        return _FakeResponse("blocked", status_code=403)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    with pytest.raises(vlr.VlrBlockedError):
        vlr.get_matches_from_event(EVENT_URL)
    assert len(requested) == 2
    assert "111111" in requested[1]


def _four_link_listing() -> str:
    """Build an event listing with four distinct match links.

    Returns:
        An HTML snippet accepted by :func:`vlr.parse_event_match_links`
        with four match URLs in order.

    Raises:
        Nothing.
    """
    return (
        '<a class="wf-module-item match-item" '
        'href="/111111/team-a-vs-team-b">A</a>'
        '<a class="wf-module-item match-item" '
        'href="/222222/team-c-vs-team-d">B</a>'
        '<a class="wf-module-item match-item" '
        'href="/333333/team-e-vs-team-f">C</a>'
        '<a class="wf-module-item match-item" '
        'href="/444444/team-g-vs-team-h">D</a>'
    )


def test_repeated_5xx_raises_blocked_at_threshold(monkeypatch, tmp_path):
    # Three consecutive HTTP 5xx responses stop the run immediately
    # (M47.1a addendum): each 5xx below the threshold is a recoverable
    # per-match skip, but the third raises VlrBlockedError and no later
    # match page is requested.
    vlr.reset_block_tracking()
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    listing = _four_link_listing()
    requested = []

    def fake_get(url, **kwargs):
        requested.append(url)
        if "event/matches" in url:
            return _FakeResponse(listing)
        return _FakeResponse("oops", status_code=503)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    with pytest.raises(vlr.VlrBlockedError):
        vlr.get_matches_from_event(EVENT_URL)
    # Listing + the first three match pages (third hits the threshold).
    assert len(requested) == 4
    assert "333333" in requested[-1]
    assert all("444444" not in url for url in requested)
    vlr.reset_block_tracking()


def test_2xx_resets_consecutive_5xx_counter(monkeypatch, tmp_path):
    # A successful 2xx response resets the consecutive-5xx counter, so
    # two 5xx responses, a success, then another 5xx never reaches the
    # three-in-a-row block threshold.
    vlr.reset_block_tracking()
    monkeypatch.setattr(cache, "DEFAULT_DB_PATH", tmp_path / "c.sqlite3")
    monkeypatch.setattr(vlr, "POLITE_DELAY_SECONDS", 0)
    listing = _four_link_listing()
    failed_matches = []

    def fake_get(url, **kwargs):
        if "event/matches" in url:
            return _FakeResponse(listing)
        if any(mid in url for mid in ("111111", "222222", "444444")):
            return _FakeResponse("oops", status_code=500)
        return _FakeResponse(MATCH_HTML)

    monkeypatch.setattr(vlr.requests, "get", fake_get)
    matches = vlr.get_matches_from_event(
        EVENT_URL, failed_matches=failed_matches
    )
    assert [m.match_id for m in matches] == ["333333"]
    assert len(failed_matches) == 3
    vlr.reset_block_tracking()


# --------------------------------------------------------------------------
# P42 D15: parse_event_listing_items and fingerprints
# --------------------------------------------------------------------------


def _mutate_first_card(html, selector, new_text, *, remove=False):
    """Mutate the first matching element of the first match card.

    Args:
        html: The listing page HTML.
        selector: The CSS selector to locate inside the first card.
        new_text: Replacement text when ``remove`` is false.
        remove: When true, remove the selected element instead.

    Returns:
        The modified HTML string.

    Raises:
        Nothing for a page whose first card has the selector.
    """
    soup = BeautifulSoup(html, "lxml")
    card = soup.select_one("a.wf-module-item.match-item")
    element = card.select_one(selector)
    if remove:
        element.decompose()
    else:
        element.string = new_text
    return str(soup)


def _mutate_first_date_label(html, new_text):
    """Replace the text of the first ``wf-label mod-large`` header.

    Args:
        html: The listing page HTML.
        new_text: Replacement label text.

    Returns:
        The modified HTML string.

    Raises:
        Nothing for a page with a date label.
    """
    soup = BeautifulSoup(html, "lxml")
    label = soup.select_one(".wf-label.mod-large")
    label.string = new_text
    return str(soup)


def test_parse_event_listing_items_links_match_existing_parser():
    # The new parser returns exactly the same links in the same order as
    # parse_event_match_links on both saved listing fixtures.
    for html in (EVENT_HTML, EVENT_UPCOMING_HTML):
        items = vlr.parse_event_listing_items(html)
        assert [item.url for item in items] == (
            vlr.parse_event_match_links(html)
        )
        assert all(item.match_id for item in items)


def test_parse_event_listing_items_real_fixture_has_fingerprints():
    # The saved upcoming listing fixture has cards (including TBD) and
    # every card yields a 64-char fingerprint with stable fields.
    items = vlr.parse_event_listing_items(EVENT_UPCOMING_HTML)
    assert items
    assert all(
        isinstance(item.fingerprint, str) and len(item.fingerprint) == 64
        for item in items
    )
    tbd_items = [
        item for item in items
        if "/t1-vs-tbd-" in item.url
    ]
    assert tbd_items


def test_fingerprint_stable_under_eta_only_change():
    # Countdown ETA text is excluded from the fingerprint.
    baseline = vlr.parse_event_listing_items(EVENT_UPCOMING_HTML)[0]
    changed = _mutate_first_card(EVENT_UPCOMING_HTML, ".ml-eta", "5h 0m")
    assert (
        vlr.parse_event_listing_items(changed)[0].fingerprint
        == baseline.fingerprint
    )


def test_fingerprint_changes_on_stable_field_changes():
    # Team-name, time, date-label and status changes all change the
    # first card's fingerprint.
    baseline = vlr.parse_event_listing_items(EVENT_UPCOMING_HTML)[0]
    variants = [
        _mutate_first_card(
            EVENT_UPCOMING_HTML, ".match-item-vs-team-name", "New Team"
        ),
        _mutate_first_card(
            EVENT_UPCOMING_HTML, ".match-item-time", "6:00 AM"
        ),
        _mutate_first_date_label(EVENT_UPCOMING_HTML, "Tue, January 12, 2027"),
        _mutate_first_card(
            EVENT_UPCOMING_HTML, ".ml-status", "LIVE"
        ),
    ]
    for variant in variants:
        items = vlr.parse_event_listing_items(variant)
        assert items[0].fingerprint is not None
        assert items[0].fingerprint != baseline.fingerprint


def test_fingerprint_none_when_required_field_missing():
    # A missing required field yields fingerprint None (unknown -> fetch).
    for selector in (
        ".match-item-time",
        ".ml-status",
        ".match-item-event-series",
        ".match-item-event",
    ):
        variant = _mutate_first_card(
            EVENT_UPCOMING_HTML, selector, "", remove=True
        )
        assert vlr.parse_event_listing_items(variant)[0].fingerprint is None
    # Missing a team-name block also yields None.
    soup = BeautifulSoup(EVENT_UPCOMING_HTML, "lxml")
    card = soup.select_one("a.wf-module-item.match-item")
    card.select_one(".match-item-vs-team-name").decompose()
    assert vlr.parse_event_listing_items(str(soup))[0].fingerprint is None


# --------------------------------------------------------------------------
# M55b2: tolerant final-page parse, drawn series, "N Maps" (task 156)
# --------------------------------------------------------------------------


def _synthetic_match_html(
    notes=("final", "Bo3"),
    scores=(2, 1),
    *,
    winner=True,
    map_blocks=(),
):
    """Build a minimal match page for parse_match unit tests.

    Args:
        notes: Header vs notes, in page order (the first is the status
            note).
        scores: ``(team1_score, team2_score)`` rendered as the two
            numeric score spans.
        winner: When ``True``, render a
            ``.match-header-vs-score-winner`` span (marks the match
            completed); when ``False``, omit it.
        map_blocks: HTML strings for ``.vm-stats-game`` blocks,
            concatenated after the header.

    Returns:
        The constructed HTML string.

    Raises:
        Nothing.
    """
    note_html = "".join(
        f'<div class="match-header-vs-note">{note}</div>'
        for note in notes
    )
    winner_html = (
        '<div class="match-header-vs-score-winner"></div>'
        if winner
        else ""
    )
    return (
        "<html><body>"
        '<div class="match-header">'
        '<a class="match-header-event" href="/event/1/test">'
        "<div><div>Test Event</div></div></a>"
        '<a class="match-header-link" href="/team/1/alpha">'
        '<div class="wf-title-med">Alpha</div></a>'
        '<a class="match-header-link" href="/team/2/beta">'
        '<div class="wf-title-med">Beta</div></a>'
        '<div class="match-header-vs-score">'
        f"{note_html}"
        '<div class="sp-hide">'
        f"<span>{scores[0]}</span><span>{scores[1]}</span>"
        "</div>"
        f"{winner_html}"
        "</div>"
        "</div>"
        f"{''.join(map_blocks)}"
        "</body></html>"
    )


def _map_block_html(name, s1, s2, *, tables=0, win_side=1):
    """Build one synthetic ``.vm-stats-game`` block.

    Args:
        name: The map name text (empty string for no name span).
        s1: Team1's displayed round score text.
        s2: Team2's displayed round score text.
        tables: Number of empty ``.ovw-table`` divs to render.
        win_side: Which side carries ``.score.mod-win`` (``1`` or
            ``2``).

    Returns:
        The block's HTML string.

    Raises:
        Nothing.
    """
    win1 = " mod-win" if win_side == 1 else ""
    win2 = " mod-win" if win_side == 2 else ""
    map_name = f"<span>{name}</span>" if name else ""
    table_html = '<div class="ovw-table"></div>' * tables
    return (
        '<div class="vm-stats-game">'
        '<div class="vm-stats-game-header">'
        f'<div class="team"><div class="score{win1}">{s1}</div></div>'
        f'<div class="map"><div>{map_name}</div></div>'
        f'<div class="team mod-right">'
        f'<div class="score{win2}">{s2}</div></div>'
        "</div>"
        f"{table_html}"
        "</div>"
    )


# Existing illegal-score and winner-mismatch blocks are data errors.
def test_parse_map_data_errors_raise_vlr_map_data_error():
    for html in (INVALID_SCORE_HTML, WINNER_MISMATCH_HTML):
        game_el = BeautifulSoup(html, "lxml").select_one(
            ".vm-stats-game"
        )
        with pytest.raises(vlr.VlrMapDataError):
            vlr._parse_map(
                game_el, Team(name="Team A"), Team(name="Team B")
            )


# Structural errors stay plain VlrParseError, not VlrMapDataError.
def test_parse_map_structural_errors_are_not_map_data_error():
    one_table = BeautifulSoup(
        _map_block_html("Ascent", "13", "5", tables=1), "lxml"
    ).select_one(".vm-stats-game")
    with pytest.raises(vlr.VlrParseError) as excinfo:
        vlr._parse_map(
            one_table, Team(name="Team A"), Team(name="Team B")
        )
    assert not isinstance(excinfo.value, vlr.VlrMapDataError)

    no_name = BeautifulSoup(
        _map_block_html("", "13", "5"), "lxml"
    ).select_one(".vm-stats-game")
    with pytest.raises(vlr.VlrParseError) as excinfo:
        vlr._parse_map(
            no_name, Team(name="Team A"), Team(name="Team B")
        )
    assert not isinstance(excinfo.value, vlr.VlrMapDataError)


T2_URLS = {
    "match_page_t2_placeholder_decider.html":
        "https://www.vlr.gg/656824/"
        "semtex-vs-rejectz-challengers-2026-sea-split-2-"
        "rest-of-sea-qualifier-r3-1-1",
    "match_page_t2_series_only.html":
        "https://www.vlr.gg/589055/"
        "gdg-vs-ever-growing-gaming-china-national-tournament-"
        "2025-split-alpha-pro-division-w1",
    "match_page_t2_bad_played_map.html":
        "https://www.vlr.gg/608873/"
        "paysandu-esports-vs-peek-challengers-2026-brazil-"
        "gamers-club-stage-1-w1",
    "tier2_match_page_forfeit.html":
        "https://www.vlr.gg/656055/"
        "team-spica-vs-le-crapaud-challengers-2026-sea-split-2-"
        "indonesia-qualifier-r1",
    "match_page_t2_bo2_draw.html":
        "https://www.vlr.gg/598842/"
        "ramboot-club-vs-kpi-gaming-challengers-2026-spain-"
        "rising-split-1-r1",
    "match_page_t2_bo2_decisive.html":
        "https://www.vlr.gg/598844/"
        "bar-a-esports-vs-dnsty-challengers-2026-spain-"
        "rising-split-1-r1",
    "match_page_t2_bye.html":
        "https://www.vlr.gg/668491/"
        "intz-vs-tbd-challengers-2026-brazil-gamers-club-stage-2-w3",
}


def _parse_t2_fixture(name, *, tolerate=False):
    """Parse one trimmed tier-2 fixture with its cached page URL.

    Args:
        name: The fixture filename under ``tests/fixtures``.
        tolerate: When ``True``, pass
            ``tolerate_final_map_errors=True`` to :func:`vlr.parse_match`
            (the opt-in final-page tolerance).

    Returns:
        The parsed :class:`scraper.models.Match`.

    Raises:
        vlr.VlrParseError: If the fixture cannot be parsed (the
            forfeit fixture is expected to raise even with
            ``tolerate=True``).
    """
    html = (FIXTURES / name).read_text(encoding="utf-8")
    return vlr.parse_match(
        html,
        T2_URLS[name],
        tolerate_final_map_errors=tolerate,
    )


# 656824: placeholder decider dropped, the two real maps are kept.
def test_t2_fixture_placeholder_decider():
    m = _parse_t2_fixture(
        "match_page_t2_placeholder_decider.html", tolerate=True
    )
    assert m.status == "completed"
    assert (m.team1_score, m.team2_score) == (2, 1)
    assert m.best_of == "Bo3"
    assert [x.map_name for x in m.maps] == ["Haven", "Split"]
    assert (m.maps[0].team1_score, m.maps[0].team2_score) == (13, 10)
    assert m.maps[0].player_stats[0].player_id == "58687"


# 589055: two TBD placeholder blocks dropped -> series-only match.
def test_t2_fixture_series_only():
    m = _parse_t2_fixture(
        "match_page_t2_series_only.html", tolerate=True
    )
    assert m.status == "completed"
    assert (m.team1_score, m.team2_score) == (2, 0)
    assert m.best_of == "Bo3"
    assert m.maps == []


# 608873: Abyss half-data invalid dropped, Pearl kept.
def test_t2_fixture_bad_played_map():
    m = _parse_t2_fixture(
        "match_page_t2_bad_played_map.html", tolerate=True
    )
    assert m.status == "completed"
    assert (m.team1_score, m.team2_score) == (0, 2)
    assert [x.map_name for x in m.maps] == ["Pearl"]
    assert (m.maps[0].team1_score, m.maps[0].team2_score) == (10, 13)
    assert m.maps[0].player_stats[0].player_id == "55192"


# The default parse path stays strict: the three recoverable t2
# fixtures still raise VlrMapDataError without the opt-in flag.
def test_t2_recoverable_fixtures_raise_by_default():
    for name in (
        "match_page_t2_placeholder_decider.html",
        "match_page_t2_series_only.html",
        "match_page_t2_bad_played_map.html",
    ):
        with pytest.raises(vlr.VlrMapDataError):
            _parse_t2_fixture(name)


# Layout-style change on a league fixture: removing mod-right turns a
# team2-won map into a winner mismatch. The default parse must raise
# (never silently drop those maps), and only the explicit opt-in may
# drop blocks.
def test_layout_change_on_league_page_still_raises_by_default():
    soup = BeautifulSoup(MATCH_HTML, "lxml")
    for el in soup.select(".vm-stats-game-header .team.mod-right"):
        el["class"] = [
            c for c in el["class"] if c != "mod-right"
        ]
    mutated = str(soup)
    with pytest.raises(vlr.VlrMapDataError):
        vlr.parse_match(mutated, MATCH_URL)
    opted = vlr.parse_match(
        mutated,
        MATCH_URL,
        tolerate_final_map_errors=True,
    )
    # With the explicit opt-in both team2-won maps are dropped and the
    # series score survives as a series-only completed match.
    assert opted.status == "completed"
    assert (opted.team1_score, opted.team2_score) == (0, 2)
    assert opted.maps == []


# 656055: a forfeit page is not final, so it still raises the same
# message as before (now as VlrMapDataError), even with tolerance on.
def test_t2_fixture_forfeit_still_raises():
    with pytest.raises(vlr.VlrMapDataError) as excinfo:
        _parse_t2_fixture(
            "tier2_match_page_forfeit.html", tolerate=True
        )
    assert str(excinfo.value) == (
        "map 'TBD' winner 'Le Crapaud' does not match final score "
        "13-0 (expected 'Team Spica')"
    )


# 598842: drawn Bo2 (1:1, "2 Maps") is completed with two maps.
def test_t2_fixture_bo2_draw():
    m = _parse_t2_fixture("match_page_t2_bo2_draw.html")
    assert m.status == "completed"
    assert (m.team1_score, m.team2_score) == (1, 1)
    assert m.best_of == "Bo2"
    assert [x.map_name for x in m.maps] == ["Split", "Bind"]
    assert (m.maps[0].team1_score, m.maps[0].team2_score) == (10, 13)
    assert (m.maps[1].team1_score, m.maps[1].team2_score) == (13, 5)
    assert m.maps[0].player_stats[0].player_id == "16139"


# 598844: decisive Bo2 row gains best_of Bo2, maps unchanged.
def test_t2_fixture_bo2_decisive():
    m = _parse_t2_fixture("match_page_t2_bo2_decisive.html")
    assert m.status == "completed"
    assert (m.team1_score, m.team2_score) == (2, 0)
    assert m.best_of == "Bo2"
    assert [x.map_name for x in m.maps] == ["Abyss", "Bind"]
    assert (m.maps[0].team1_score, m.maps[0].team2_score) == (13, 11)
    assert (m.maps[1].team1_score, m.maps[1].team2_score) == (13, 9)
    assert m.maps[0].player_stats[0].player_id == "5199"


# 668491: a 0:2 BYE with a final note stays upcoming (Bo3).
def test_t2_fixture_bye_stays_upcoming():
    m = _parse_t2_fixture("match_page_t2_bye.html")
    assert m.status == "upcoming"
    assert m.best_of == "Bo3"


# A final page whose only invalid block is structural still raises.
def test_final_page_structural_map_error_still_raises():
    block = _map_block_html("Ascent", "13", "5", tables=1)
    html = _synthetic_match_html(map_blocks=[block])
    with pytest.raises(vlr.VlrParseError) as excinfo:
        vlr.parse_match(
            html,
            "https://www.vlr.gg/900001/x",
            tolerate_final_map_errors=True,
        )
    assert not isinstance(excinfo.value, vlr.VlrMapDataError)


# A live page with a data-invalid map block still raises.
def test_live_page_data_error_still_raises():
    html = _synthetic_match_html(
        notes=("live", "Bo3"),
        scores=(0, 1),
        winner=False,
        map_blocks=[INVALID_SCORE_HTML],
    )
    with pytest.raises(vlr.VlrMapDataError):
        vlr.parse_match(
            html,
            "https://www.vlr.gg/900002/x",
            tolerate_final_map_errors=True,
        )


# A final page without a winner span and unequal scores is upcoming.
def test_final_page_unequal_scores_without_winner_stays_upcoming():
    html = _synthetic_match_html(
        notes=("final", "Bo3"), scores=(2, 0), winner=False
    )
    m = vlr.parse_match(html, "https://www.vlr.gg/900003/x")
    assert m.status == "upcoming"


# A 0:0 final without a winner span stays upcoming (not a draw).
def test_final_page_zero_zero_stays_upcoming():
    html = _synthetic_match_html(
        notes=("final", "Bo2"), scores=(0, 0), winner=False
    )
    m = vlr.parse_match(html, "https://www.vlr.gg/900004/x")
    assert m.status == "upcoming"


# A Bo3 note wins over a "2 Maps" note for best_of, regardless of the
# note order (the maps note comes last here, so a naive reversed
# single-rule scan would wrongly pick Bo2).
def test_bo_note_wins_over_maps_note():
    html = _synthetic_match_html(
        notes=("final", "Bo3", "2 Maps"), scores=(2, 1), winner=True
    )
    m = vlr.parse_match(html, "https://www.vlr.gg/900005/x")
    assert m.best_of == "Bo3"


# A live 1:1 page with no winner span stays live (not a draw).
def test_live_page_tied_score_stays_live():
    html = _synthetic_match_html(
        notes=("live", "Bo2"), scores=(1, 1), winner=False
    )
    m = vlr.parse_match(html, "https://www.vlr.gg/900007/x")
    assert m.status == "live"


# A final 1:1 page without a winner span but a non-Bo2 format stays
# upcoming (the draw rule is restricted to Bo2).
def test_final_page_non_bo2_tie_stays_upcoming():
    html = _synthetic_match_html(
        notes=("final", "Bo3"), scores=(1, 1), winner=False
    )
    m = vlr.parse_match(html, "https://www.vlr.gg/900008/x")
    assert m.status == "upcoming"


# The tolerant pass logs one WARNING per dropped invalid map block.
def test_tolerant_drop_warns_once_per_block(caplog):
    blocks = [
        _map_block_html("Ascent", "13", "12", tables=0, win_side=2),
        _map_block_html("Lotus", "13", "12", tables=0, win_side=2),
    ]
    html = _synthetic_match_html(map_blocks=blocks)
    caplog.set_level(logging.WARNING)
    m = vlr.parse_match(
        html,
        "https://www.vlr.gg/900006/x",
        tolerate_final_map_errors=True,
    )
    assert m.maps == []
    warnings = [
        r for r in caplog.records
        if "dropped invalid map block" in r.getMessage()
    ]
    assert len(warnings) == 2
    assert "match 900006: dropped invalid map block" in caplog.text
