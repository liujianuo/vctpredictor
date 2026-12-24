"""Scraping logic for vlr.gg.

vls.gg has no public API, so this module scrapes its HTML with
requests + BeautifulSoup. Page structure may change over time and
break the selectors below — that is a known fragility. All network
errors surface as :class:`VlrFetchError` and all missing-selector
problems as :class:`VlrParseError`, never as raw bs4 exceptions.

Parse functions (``parse_match``, ``parse_event_match_links``) are
pure: they take an HTML string and do no I/O, so they can be tested
against saved fixtures.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from .cache import (
    get_cached_match,
    get_cached_page,
    list_cached_match_ids,
    list_cached_page_urls,
    set_cached_match,
    set_cached_page,
)
from .models import IllegalScoreError, MapResult, Match, PlayerStats, Team, VetoAction

logger = logging.getLogger(__name__)

BASE_URL = "https://www.vlr.gg"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
# The token robots.txt rules are matched against. RobotFileParser matches
# only the token before the first "/" in the agent string it is given, so
# passing USER_AGENT ("Mozilla/5.0 ...") would silently resolve to
# "mozilla" and never hit a targeted "User-agent: <botname>" block. The
# actual HTTP requests keep the browser UA (USER_AGENT) so vlr.gg's edge
# layer treats them as ordinary browsing; robots permission is judged
# under this explicit bot token instead.
ROBOTS_USER_AGENT = "vct-predictor-scraper"
REQUEST_TIMEOUT = 15
# Delay between consecutive uncached match fetches, to be polite to vlr.gg.
POLITE_DELAY_SECONDS = 1.0
# Consecutive HTTP 5xx responses before a run stops immediately: repeated
# server errors mean the site is unhealthy, not one bad page (M47.1a
# addendum). Reset on any 2xx and at the start of each scrape run.
MAX_CONSECUTIVE_5XX = 3
# The live count backing :data:`MAX_CONSECUTIVE_5XX`; mutated only by
# :func:`_raise_for_status` and :func:`reset_block_tracking`.
_consecutive_5xx_responses = 0
# Where vlr.gg publishes its robots.txt; checked once per CLI run, before any
# event URL is fetched (see scrape.py).
ROBOTS_URL = BASE_URL + "/robots.txt"

_MATCH_ID_RE = re.compile(r"/(\d+)/")
_BO_RE = re.compile(r"Bo\d+")
# A header note such as "2 Maps" names the series format when no
# Bo<N> note is present (drawn Bo2 pages render "2 Maps").
_MAPS_NOTE_RE = re.compile(r"(\d+) Maps?")
_TEAM_ID_RE = re.compile(r"/team/(\d+)")
_PLAYER_ID_RE = re.compile(r"/player/(\d+)")
_EVENT_ID_RE = re.compile(r"^/event/(\d+)/")
# A veto-note segment naming an acting team and an action, e.g.
# "NAVI ban Haven" / "FUT pick Split". The team token is any
# non-empty run of characters before the action keyword (vlr.gg uses
# short abbreviations like "NAVI"/"FUT"/"KRX"); the map is everything
# after it. "ban|pick" is matched before the decider pattern below.
_VETO_BAN_PICK_RE = re.compile(r"^(?P<team>.+?) (?P<action>ban|pick) (?P<map>.+)$")
# A veto-note segment naming the decider map, e.g. "Sunset remains".
_VETO_DECIDER_RE = re.compile(r"^(?P<map>.+) remains$")
# Safety net for classifying a header note that _parse_veto_note cannot
# parse (M54/D10): if the text looks veto-like (a ban/pick/remains
# keyword) it is an unrecognized veto note and must WARN, never be
# silently filed as an admin note.
_VETO_LIKE_RE = re.compile(r"\b(ban|pick|remains)\b", re.IGNORECASE)


class VlrError(Exception):
    """Base class for all errors raised by this module."""


class VlrFetchError(VlrError):
    """A network/HTTP failure while fetching a page."""


class VlrBlockedError(VlrError):
    """vlr.gg blocked us (403/429 or repeated 5xx): stop immediately.

    Raised on HTTP 403 or 429, including on the robots.txt request, or
    after :data:`MAX_CONSECUTIVE_5XX` consecutive HTTP 5xx responses.
    Deliberately not part of :data:`RECOVERABLE_EXCEPTIONS`, so the
    per-match and per-event isolation layers do not swallow it and
    keep sending requests after the site has blocked or rate-limited
    us (M47.1a addendum).
    """


class VlrParseError(VlrError):
    """Expected structure was missing from a fetched page."""


class VlrMapDataError(VlrParseError):
    """A map block's result data failed a validity check.

    Raised by :func:`_parse_map` for data-validity failures only: an
    illegal final score, an overtime margin under 2, a broken
    half-split round invariant, or a declared winner that contradicts
    the final score. Structural page failures (missing map name, an
    unexpected ``.ovw-table`` count, a player row with no name) stay
    plain :class:`VlrParseError`. A subclass, so it is already covered
    by :data:`RECOVERABLE_EXCEPTIONS`. :func:`parse_match` can
    optionally tolerate a bad map block on a finished page when the
    caller explicitly opts in (``tolerate_final_map_errors=True``,
    used only by the offline tier-2 backfill); by default it still
    fails loudly on any such error, including a layout change.
    """


class VlrRobotsError(VlrError):
    """A URL is disallowed by the site's robots.txt."""


# The failure types that mean "this one match/event went wrong", not
# "the whole run is broken": ``get_matches_from_event`` catches these
# per match (log and skip) and ``scrape.main`` catches the same set
# per event (log and skip). Defined once here — rather than duplicated
# at each catch site — so the two error-isolation layers cannot
# silently diverge when a new recoverable exception type is added.
RECOVERABLE_EXCEPTIONS = (VlrFetchError, VlrParseError, IllegalScoreError)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def extract_match_id(url: str) -> str:
    """Return the numeric match id from a vlr.gg match URL.

    Example: ``https://www.vlr.gg/712803/...`` -> ``"712803"``.
    A bare numeric id (``"712803"``) is accepted as-is. Event-page
    URLs (which also contain a numeric id, the event id) are rejected
    so a wrong id never becomes a cache key.

    Args:
        url: A vlr.gg match URL (absolute or relative), a bare numeric
            match id string, or an event-page URL. Any query string
            (``?...``) or fragment (``#...``) is stripped before
            parsing.

    Returns:
        The numeric match id as a string, e.g. ``"712803"``.

    Raises:
        VlrParseError: If ``url`` is an event page (contains
            ``"/event/"``), or if no numeric id can be found in it.
    """
    url = url.split("?", 1)[0].split("#", 1)[0]
    if "/event/" in url:
        raise VlrParseError(f"URL is an event page, not a match page: {url!r}")
    if url.isdigit():
        return url
    m = _MATCH_ID_RE.search(url)
    if m is None:
        raise VlrParseError(f"could not extract a numeric match id from URL: {url!r}")
    return m.group(1)


def _parse_int(text: str) -> int | None:
    """Best-effort parse of a stripped string as an integer.

    Args:
        text: The text to parse, e.g. text scraped from a score span.
            Leading/trailing whitespace is stripped before parsing.

    Returns:
        The parsed ``int``, or ``None`` if ``text`` (after stripping)
        is not a valid integer literal (e.g. ``""``, ``"-"``, ``"TBD"``).
    """
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        return None


def _parse_float(text: str) -> float | None:
    """Best-effort parse of a stripped string as a float.

    Mirrors :func:`_parse_int`'s best-effort-``None`` convention, with
    one extra accommodation: vlr.gg renders percentage columns (KAST,
    HS%) as ``"74%"`` / ``"27%"``, so an optional trailing ``%``
    sign is stripped before parsing. Whole numbers parse to floats
    (``"171"`` -> ``171.0``) so callers can rely on a uniform float
    type for all continuous stats.

    Args:
        text: The text to parse, e.g. text scraped from a stats cell.
            Leading/trailing whitespace and one optional trailing
            ``%`` are stripped before parsing.

    Returns:
        The parsed ``float``, or ``None`` if ``text`` (after
        stripping) is not a valid float literal (e.g. ``""``,
        ``"-"``, ``"TBD"``).
    """
    text = text.strip().rstrip("%")
    try:
        return float(text)
    except ValueError:
        return None


def _parse_team(link_el) -> Team:
    """Parse a team from a ``.match-header-link`` element.

    Args:
        link_el: A BeautifulSoup ``Tag`` for one ``.match-header-link``
            element from a match header, containing the team name
            (``.wf-title-med``) and, in its ``href``, the team's vlr.gg
            page URL.

    Returns:
        A :class:`scraper.models.Team` with the parsed name and, when
        the ``href`` matches ``/team/<id>``, its numeric ``team_id``
        (``None`` if the id could not be extracted).

    Raises:
        VlrParseError: If no team name (``.wf-title-med``) is found,
            or it is empty.
    """
    name_el = link_el.select_one(".wf-title-med")
    name = name_el.get_text(strip=True) if name_el is not None else ""
    if not name:
        raise VlrParseError("team link found without a team name (.wf-title-med)")
    href = link_el.get("href") or ""
    m = _TEAM_ID_RE.search(href)
    return Team(name=name, team_id=m.group(1) if m else None)


def _parse_player_stats_table(table_el, team_name: str) -> list[PlayerStats]:
    """Parse one team's player-stats table from a map's stats block.

    vlr.gg renders each completed map's per-player stats as two
    ``.ovw-table`` divs (not ``<table>`` elements) inside its
    ``.vm-stats-game`` block — one per team, in document order
    (team1 first, team2 second) — mirroring the DOM-order convention
    ``_parse_map`` already uses for scores. Each table has one header
    row (``.ovw-row.mod-head``, skipped) and one row per player
    (``.ovw-row``). A player row carries a ``.ovw-player-name``, a
    ``.ovw-agents`` cell with one ``<img>`` per agent the player used
    on the map, and one ``[data-col]`` cell per stat column; the
    column name lives in the ``data-col`` attribute (on the cell
    itself, or on inner ``.ovw-kda-stat`` spans for the K/D/A trio)
    and the map-total value in that cell's nested ``.side.mod-both``
    span. Only the ``mod-both`` value is read — the ``mod-t``/
    ``mod-ct`` half splits belong to a later milestone (roadmap M6).

    Args:
        table_el: A BeautifulSoup ``Tag`` for one ``.ovw-table``
            element within a per-map ``.vm-stats-game`` block.
        team_name: The resolved ``Team.name`` this table's players
            belong to (the plan's positional convention — the table's
            DOM position pins it to team1 or team2, so the
            ``.ovw-player-tag`` abbreviation is never needed). Stored
            on every returned ``PlayerStats``.

    Returns:
        A list of :class:`scraper.models.PlayerStats`, one per player
        row in table order. Empty/unparseable numeric cells parse to
        ``None`` via the same best-effort convention as
        ``_parse_int``/``_parse_float`` (e.g. a future ``"-"`` value),
        never raising; ``agents`` holds every agent image's ``alt``
        text in render order (an agent swap mid-map yields more than
        one entry). ``player_id`` is parsed from the row's
        ``/player/<id>/`` link, or ``None`` when no such link exists
        (a best-effort miss, surfaced later by M43b rather than
        failing the parse here).

    Raises:
        VlrParseError: If a player row has no ``.ovw-player-name``
            or it is empty — the table exists but its shape is
            broken, so this fails loudly (per the module's
            fail-loud-on-unrecognized-structure convention) rather
            than silently dropping the row.
    """
    players: list[PlayerStats] = []
    for row_el in table_el.select(".ovw-row"):
        if "mod-head" in (row_el.get("class") or []):
            continue
        name_el = row_el.select_one(".ovw-player-name")
        player_name = name_el.get_text(strip=True) if name_el is not None else ""
        if not player_name:
            raise VlrParseError(
                "player stats row without a player name (.ovw-player-name)"
            )
        player_id = None
        for link_el in row_el.select("a[href]"):
            href = link_el.get("href") or ""
            id_match = _PLAYER_ID_RE.search(href)
            if id_match:
                player_id = id_match.group(1)
                break
        cells = {}
        for el in row_el.select("[data-col]"):
            side_el = el.select_one(".side.mod-both")
            cells[el.get("data-col")] = (
                side_el.get_text(strip=True) if side_el is not None else ""
            )
        agents = [
            img.get("alt") for img in row_el.select(".ovw-agents img") if img.get("alt")
        ]
        players.append(
            PlayerStats(
                player_name=player_name,
                team_name=team_name,
                player_id=player_id,
                rating=_parse_float(cells.get("rating2", "")),
                acs=_parse_float(cells.get("acs", "")),
                kills=_parse_int(cells.get("kills", "")),
                deaths=_parse_int(cells.get("deaths", "")),
                assists=_parse_int(cells.get("assists", "")),
                adr=_parse_float(cells.get("adr", "")),
                kast=_parse_float(cells.get("kast", "")),
                hs_pct=_parse_float(cells.get("hsp", "")),
                first_kills=_parse_int(cells.get("fb", "")),
                first_deaths=_parse_int(cells.get("fd", "")),
                agents=agents,
            )
        )
    return players


def _parse_half_split(team_div_el):
    """Parse one team's attack/defense half-split round counts from a map header.

    vlr.gg renders each played map's per-team half breakdown as two or
    three sibling ``<span>`` elements inside the team's ``.team`` div
    in its ``.vm-stats-game-header`` (e.g. ``<span class="mod-ct">4</span>
    / <span class="mod-t">2</span>``). Span **DOM order is the half
    order**: the first recognized ``mod-t``/``mod-ct`` span is always
    the team's first-half round count, the second its second-half
    count — which side a team started on is not fixed, so the half
    slot comes from position among the recognized half spans, never
    from the class — while each span's class names the side: ``mod-t``
    = attacking that half, ``mod-ct`` = defending. A third
    ``mod-ot`` span (maps that went to overtime) carries the team's
    total OT rounds; it is read for completeness but not returned,
    since the header markup exposes OT only as a combined per-team
    total, not per side — so the returned atk/def totals are
    regulation-only by design (plan assumption).

    Args:
        team_div_el: A BeautifulSoup ``Tag`` for one ``.team`` div
            inside a ``.vm-stats-game-header``, containing the team's
            ``.score`` div plus the half ``<span>`` siblings.

    Returns:
        A 4-tuple ``(first_half_rounds, second_half_rounds,
        atk_rounds, def_rounds)``. The half values are the parsed
        round counts of the first two recognized ``mod-t``/``mod-ct``
        spans in DOM order (the regulation halves) — position among
        the recognized spans only, so an unrelated span rendered ahead
        of them cannot shift a half's count into the wrong slot;
        ``atk_rounds``/``def_rounds`` are the sums
        of the ``mod-t``/``mod-ct`` spans (regulation only — a
        ``mod-ot`` value is excluded), or ``None`` for a side whose
        span never parsed — e.g. a live match's in-progress half
        rendering only the currently active side's count — never a
        fabricated ``0``, which would be indistinguishable from a team
        genuinely winning zero rounds on that side. ``(None, None,
        None, None)`` when no span carries a recognized
        ``mod-t``/``mod-ct`` class — e.g. an upcoming match's TBD
        placeholder block, whose spans have a bare ``mod-`` class —
        the same soft-missing treatment ``duration``/``winner`` get
        elsewhere in ``_parse_map``, not a raise.

    Raises:
        Nothing; unparseable span text (e.g. ``"-"``) is treated as
        missing via :func:`_parse_int`'s best-effort-``None``
        convention, and an unrecognized span class is ignored.
    """
    first_half_rounds: int | None = None
    second_half_rounds: int | None = None
    atk_rounds: int | None = None
    def_rounds: int | None = None
    # ``recognized`` is the span's position among the mod-t/mod-ct
    # spans only (incremented before the parse check, so an unparseable
    # first-half value does not shift the second half into the
    # first-half slot). The raw DOM index is deliberately not used: an
    # unrelated <span> rendered ahead of the two half spans (e.g. a
    # seed number or flag icon) must not swap or null a half's count.
    recognized = 0
    for span_el in team_div_el.select("span"):
        classes = span_el.get("class") or []
        if "mod-t" in classes:
            side = "atk"
        elif "mod-ct" in classes:
            side = "def"
        else:
            # mod-ot (third span on OT maps) and the upcoming
            # placeholder's bare "mod-" class contribute to neither
            # the atk/def totals nor the regulation half slots.
            continue
        recognized += 1
        value = _parse_int(span_el.get_text(strip=True))
        if value is None:
            continue
        if side == "atk":
            atk_rounds = value if atk_rounds is None else atk_rounds + value
        else:
            def_rounds = value if def_rounds is None else def_rounds + value
        if recognized == 1:
            first_half_rounds = value
        elif recognized == 2:
            second_half_rounds = value
    if recognized == 0:
        return None, None, None, None
    return first_half_rounds, second_half_rounds, atk_rounds, def_rounds


def _parse_map(game_el, team1: Team, team2: Team) -> MapResult:
    """Parse one played map's result from a ``.vm-stats-game`` block.

    Args:
        game_el: A BeautifulSoup ``Tag`` for one ``.vm-stats-game``
            element, expected to contain a ``.vm-stats-game-header``
            with the map name, per-team score, win indicator and
            duration, plus (for real maps) two ``.ovw-table`` stat
            blocks, one per team.
        team1: The match's team1, used to resolve the map winner's
            name when the ``.score.mod-win`` element is on the
            left-hand (``mod-1``) side, and to label the first
            ``.ovw-table``'s players.
        team2: The match's team2, used to resolve the map winner's
            name when the ``.score.mod-win`` element is on the
            right-hand (``mod-right``) side, and to label the second
            ``.ovw-table``'s players.

    Returns:
        A :class:`scraper.models.MapResult` with the parsed map name,
        both teams' scores (``None`` for any that could not be parsed
        as an integer), the winner's team name (``None`` if no
        ``.score.mod-win`` element was found, or if either score is
        missing so the declared winner cannot be verified against the
        final scores), the map duration, and — when the map rendered
        two ``.ovw-table`` stat blocks — ``player_stats`` (every
        player-map stat line, team1 rows then team2 rows) and
        ``agent_picks`` (a dict mapping each team's resolved name to
        the list of agents its players used, one entry per player in
        table row order, first-listed agent only), and the eight
        half-split fields (``team1_first_half_rounds``,
        ``team1_second_half_rounds``, ``team1_atk_rounds``,
        ``team1_def_rounds`` and the team2 counterparts) parsed from
        the header's per-team ``mod-t``/``mod-ct``/``mod-ot`` spans
        (regulation-only atk/def totals; see
        :func:`_parse_half_split`). All eight are ``None`` when the
        header rendered no recognized half spans (e.g. an
        upcoming/TBD placeholder block), and the unparsed side's
        atk/def field is ``None`` (not a fabricated ``0``) when only
        one of the two sides' spans parsed (e.g. a live in-progress
        map mid-half). A map block with
        no ``.ovw-table`` at all (e.g. a future awarded/abandoned map
        that never rendered stats) yields ``player_stats == []`` and
        ``agent_picks is None`` — the same soft-missing treatment
        ``duration``/``winner`` get — while a block with exactly one
        table is a structural break and raises (see Raises).

    Raises:
        VlrParseError: If ``game_el`` has no ``.vm-stats-game-header``,
            or the header has no map name (``.map div span``), or the
            parsed half-split data violates a round-count invariant
            (combined first half != 12, or combined second half > 12,
            propagated from :meth:`MapResult.__post_init__` — checked
            only on finished maps, since a live in-progress map's
            partial counts legitimately violate them), or the
            parsed final score is illegal (a winner with fewer than
            13 rounds, or an overtime scoreline with margin < 2), or
            the winner label contradicts the final scores (the
            winning side must be the one with more rounds), or the
            block has a non-0/non-2 count of ``.ovw-table`` elements
            (one team's stats missing is a broken render, not a valid
            soft-missing state), or a player row inside a present
            table has no ``.ovw-player-name`` (propagated from
            :func:`_parse_player_stats_table`). The illegal-score,
            half-split-invariant and winner-mismatch cases raise
            :class:`VlrMapDataError` (a :class:`VlrParseError`
            subclass) and include the map name and both scores in the
            message; the structural cases raise plain
            :class:`VlrParseError`.
    """
    header_el = game_el.select_one(".vm-stats-game-header")
    if header_el is None:
        raise VlrParseError("vm-stats-game block without .vm-stats-game-header")

    # Map name is the direct text of the innermost <span> in the map
    # header (the "PICK"/"BAN" labels are nested spans, so recursive
    # text would include them).
    map_span = header_el.select_one(".map div span")
    map_name = ""
    if map_span is not None:
        direct = map_span.find(string=True, recursive=False)
        map_name = direct.strip() if direct else ""
    if not map_name:
        raise VlrParseError("map block without a map name (.map div span)")

    score_els = header_el.select(".team .score")
    team1_score = (
        _parse_int(score_els[0].get_text(strip=True)) if len(score_els) >= 1 else None
    )
    team2_score = (
        _parse_int(score_els[1].get_text(strip=True)) if len(score_els) >= 2 else None
    )

    # Attack/defense half splits from the header's per-team spans.
    # One .team div per side in DOM order (team1 first), the same
    # positional convention used for .team .score above. The
    # upcoming/TBD placeholder blocks render spans with a bare
    # "mod-" class; _parse_half_split returns all-None for those, so
    # placeholder data never reaches MapResult's half invariants.
    team_divs = header_el.select(".team")
    team1_half = (
        _parse_half_split(team_divs[0]) if len(team_divs) >= 1 else (None,) * 4
    )
    team2_half = (
        _parse_half_split(team_divs[1]) if len(team_divs) >= 2 else (None,) * 4
    )

    win_el = header_el.select_one(".score.mod-win")
    winner = None
    if win_el is not None:
        parent = win_el.find_parent("div", class_="team")
        if parent is not None and "mod-right" in (parent.get("class") or []):
            winner = team2.name
        else:
            winner = team1.name

    # A declared winner is only trustworthy when both final scores
    # parsed. If either score is missing (e.g. a forfeited/awarded map
    # renders "-" for one side), the win-element fallback above can
    # label the wrong team (it defaults to team1 when the ancestor
    # lookup fails), and MapResult's own validation skips maps with a
    # None score — so an unverified, possibly-wrong winner would reach
    # the cache unchecked. Drop the winner (None) instead: the map is
    # kept with its known score(s) but no asserted winner.
    if winner is not None and (team1_score is None or team2_score is None):
        winner = None

    # Cross-check the winner label against the final scores: a
    # finished map's winner must be the side with more rounds. This
    # catches the win-element fallback above (when the
    # ``.score.mod-win`` ancestor lookup fails and the code defaults
    # to ``team1`` even if team2 actually won) before an inconsistent
    # MapResult reaches the cache. ``MapResult`` itself cannot do this
    # check - it stores only the winner's *name*, not which side it
    # was - so it lives here where both team names and scores are
    # known. Equal scores with a declared winner are already rejected
    # below by ``MapResult`` score validation (a winner must reach 13
    # and OT margins must be >= 2), so they are skipped here. The
    # missing-score case (one side None) never reaches this check: the
    # winner was already dropped above as unverifiable.
    if (
        winner is not None
        and team1_score is not None
        and team2_score is not None
        and team1_score != team2_score
    ):
        expected_winner = (
            team1.name if team1_score > team2_score else team2.name
        )
        if winner != expected_winner:
            raise VlrMapDataError(
                f"map {map_name!r} winner {winner!r} does not match final "
                f"score {team1_score}-{team2_score} (expected "
                f"{expected_winner!r})"
            )

    duration_el = header_el.select_one(".map-duration")
    duration = duration_el.get_text(strip=True) if duration_el is not None else None

    # Per-player stats and agent picks. A real map renders exactly two
    # .ovw-table blocks (one per team, team1 in document order first),
    # each parsed positionally like the scores above. Zero tables is
    # the soft-missing case (e.g. a future awarded/abandoned map that
    # never rendered stats): player_stats stays [] and agent_picks
    # None, the same treatment _parse_map already gives duration/
    # winner. Any other count is a structural break — a half-rendered
    # table set would silently drop one team's stats, so it fails
    # loudly (per the fail-loud-on-unrecognized-structure convention)
    # instead. The upcoming-match placeholder blocks also carry two
    # tables; their rows have player names but empty stat cells and no
    # agents, which parse to None/[] here — parse_match discards the
    # whole block by its "TBD" map name afterwards, so no placeholder
    # data ever reaches the cache.
    tables = game_el.select(".ovw-table")
    player_stats: list[PlayerStats] = []
    agent_picks = None
    if len(tables) not in (0, 2):
        raise VlrParseError(
            f"map {map_name!r} has {len(tables)} .ovw-table blocks, "
            f"expected 0 (no stats rendered) or 2 (one per team)"
        )
    if len(tables) == 2:
        team1_stats = _parse_player_stats_table(tables[0], team1.name)
        team2_stats = _parse_player_stats_table(tables[1], team2.name)
        player_stats = team1_stats + team2_stats
        # agent_picks is a composition-summary convenience: exactly one
        # entry per player row, in table order, using only the
        # first-listed agent for players who swapped mid-map (vlr.gg's
        # markup does not label which agent was primary). The full swap
        # history is never lost — it stays on PlayerStats.agents. A
        # player with no agents at all contributes an empty string so
        # the one-entry-per-player / row-order alignment holds.
        agent_picks = {
            team1.name: [ps.agents[0] if ps.agents else "" for ps in team1_stats],
            team2.name: [ps.agents[0] if ps.agents else "" for ps in team2_stats],
        }

    try:
        return MapResult(
            map_name=map_name,
            team1_score=team1_score,
            team2_score=team2_score,
            winner=winner,
            duration=duration,
            agent_picks=agent_picks,
            player_stats=player_stats,
            team1_first_half_rounds=team1_half[0],
            team1_second_half_rounds=team1_half[1],
            team1_atk_rounds=team1_half[2],
            team1_def_rounds=team1_half[3],
            team2_first_half_rounds=team2_half[0],
            team2_second_half_rounds=team2_half[1],
            team2_atk_rounds=team2_half[2],
            team2_def_rounds=team2_half[3],
        )
    except ValueError as exc:
        # An illegal final score or a broken half-split invariant is a
        # data problem, not a programming error, so it surfaces
        # through the module's error taxonomy (VlrMapDataError, a
        # VlrParseError subclass) rather than as a raw ValueError. By
        # default it still aborts the whole match parse — fail loudly,
        # never silently skip-and-continue with a wrong label. Only a
        # caller that explicitly opts in to final-page tolerance drops
        # the map block with a WARNING instead.
        raise VlrMapDataError(
            f"invalid map data for map {map_name!r} "
            f"({team1_score}-{team2_score}): {exc}"
        ) from exc


def _parse_veto_note(note_text: str) -> list[VetoAction]:
    """Parse a match page's veto log free text into structured actions.

    vlr.gg renders a Bo3 match's bans/picks/decider as a single
    semicolon-separated string in the ``.match-header-note`` element,
    e.g. ``"NAVI ban Haven; FUT ban Breeze; NAVI pick Split; ...;
    Sunset remains"``. Each non-empty segment is matched against the
    ban/pick pattern (``"<team> ban <map>"`` / ``"<team> pick <map>"``)
    first, then the decider pattern (``"<map> remains"``); anything
    matching neither fails loudly via :class:`VlrParseError` rather
    than being silently skipped, so an unrecognized phrasing (e.g. a
    new vlr.gg wording) never turns into a silently wrong or missing
    veto action.

    Args:
        note_text: The stripped text of the ``.match-header-note``
            element, semicolon-separated. May be empty or contain
            empty/whitespace-only segments (e.g. a stray trailing
            ``";"``); those are dropped, not errors.

    Returns:
        A list of :class:`scraper.models.VetoAction` in segment order,
        with ``step_index`` numbered 0, 1, 2, ... over the emitted
        actions (empty segments do not consume an index). An empty or
        all-whitespace ``note_text`` yields an empty list.

    Raises:
        VlrParseError: If any non-empty segment matches neither the
            ban/pick pattern nor the decider pattern. The message
            includes the raw segment text and its 0-based index within
            the semicolon-separated note.
    """
    actions: list[VetoAction] = []
    for idx, segment in enumerate(note_text.split(";")):
        segment = segment.strip()
        if not segment:
            continue
        m = _VETO_BAN_PICK_RE.match(segment)
        if m is not None:
            actions.append(
                VetoAction(
                    step_index=len(actions),
                    team=m.group("team"),
                    action=m.group("action"),
                    map_name=m.group("map"),
                )
            )
            continue
        m = _VETO_DECIDER_RE.match(segment)
        if m is not None:
            actions.append(
                VetoAction(
                    step_index=len(actions),
                    team=None,  # forced, not chosen by either team
                    action="decider",
                    map_name=m.group("map"),
                )
            )
            continue
        raise VlrParseError(
            f"unrecognized veto note segment #{idx}: {segment!r}"
        )
    return actions


def _select_veto_actions(
    note_texts: list[str], match_id: str, url: str
) -> list[VetoAction]:
    """Select the single veto note among a match header's notes (M54).

    A vlr.gg match header may carry several ``.match-header-note`` divs:
    admin notes such as "Map 3 stats are incomplete due to lobby remake."
    can appear before the veto note. Each stripped text is classified as:

    - empty or whitespace, or parsing to ``[]`` -> ignored silently;
    - :func:`_parse_veto_note` succeeds with >= 1 action -> veto, unless
      an action's map name still contains a veto keyword (e.g. a
      comma-separated note like ``"NAVI ban Haven, FUT ban Breeze"``
      whose tail the regex absorbed into the map), which is classified
      as unrecognized rather than accepted as a veto;
    - :func:`_parse_veto_note` raises and the text is veto-like (it
      contains ``;`` or matches :data:`_VETO_LIKE_RE`) -> unrecognized;
    - :func:`_parse_veto_note` raises and the text is not veto-like ->
      non-veto (admin / forfeit / technical note).

    Outcome rules (D11): exactly one veto note and zero unrecognized
    returns its actions and logs each non-veto note at INFO. Zero veto
    and zero unrecognized yields ``[]`` with the same INFO line(s). Any
    unrecognized note yields ``[]`` and a WARNING containing
    ``"unrecognized veto note phrasing; veto_actions left empty"`` plus
    the :class:`VlrParseError` text, even when another note parsed
    (ambiguous means never guess). Two or more veto notes yield ``[]``
    and a WARNING. No notes yields ``[]`` with no log.

    Args:
        note_texts: The stripped texts of every ``.match-header-note``
            element in DOM order.
        match_id: The match id used in log messages.
        url: The match page URL used in log messages.

    Returns:
        The veto :class:`scraper.models.VetoAction` list of the single
        veto note, or ``[]`` when there is no veto note, an
        unrecognized veto-like note, or more than one veto note.

    Raises:
        Nothing (:class:`VlrParseError` from :func:`_parse_veto_note` is
        caught and classified).
    """
    veto_lists: list[list[VetoAction]] = []
    unrecognized: list[VlrParseError] = []
    for text in note_texts:
        if not text:
            continue
        try:
            actions = _parse_veto_note(text)
        except VlrParseError as exc:
            if ";" in text or _VETO_LIKE_RE.search(text):
                unrecognized.append(exc)
            else:
                logger.info(
                    "match %s (%s): ignoring non-veto header note %r",
                    match_id,
                    url,
                    text,
                )
            continue
        if actions:
            absorbed = any(
                _VETO_LIKE_RE.search(action.map_name)
                for action in actions
            )
            if absorbed:
                unrecognized.append(
                    VlrParseError(
                        "unrecognized veto note phrasing: "
                        f"{text!r}"
                    )
                )
            else:
                veto_lists.append(actions)
    if unrecognized:
        details = "; ".join(str(exc) for exc in unrecognized)
        logger.warning(
            "match %s (%s): unrecognized veto note phrasing; "
            "veto_actions left empty: %s",
            match_id,
            url,
            details,
        )
        return []
    if len(veto_lists) >= 2:
        logger.warning(
            "match %s (%s): %d veto notes found; "
            "veto_actions left empty",
            match_id,
            url,
            len(veto_lists),
        )
        return []
    if veto_lists:
        return veto_lists[0]
    return []


# --------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------


def _http_get(
    url: str,
    *,
    stream: bool = False,
    allow_redirects: bool = True,
) -> requests.Response:
    """GET ``url`` over HTTP with the standard UA header and timeout.

    Shared by :func:`fetch_page`, :func:`fetch_bytes` and
    :func:`fetch_robots_parser` so the fetches cannot drift apart in
    transport-level behavior (header, timeout, network-error
    conversion). Deliberately does *not* call ``raise_for_status``:
    status handling differs per caller (``fetch_page`` treats any
    non-2xx as fatal; ``fetch_robots_parser`` maps 4xx responses to
    allow-all/disallow-all parsers per ``RobotFileParser.read``'s
    convention and treats only 5xx as fatal), so that part stays with
    the callers via :func:`_raise_for_status`.

    Args:
        url: The absolute URL to GET.
        stream: When ``True``, pass ``stream=True`` to
            :func:`requests.get` so the body is read lazily via
            ``iter_content`` instead of buffered in full. Defaults to
            ``False`` (the existing buffered behavior).
        allow_redirects: Whether :mod:`requests` may follow HTTP
            redirects. Defaults to ``True``; :func:`fetch_bytes`
            passes ``False`` so a redirect cannot point the fetch at a
            different host.

    Returns:
        The raw :class:`requests.Response` (status not yet checked).

    Raises:
        VlrFetchError: If the HTTP request fails at the transport level
            (network error or timeout — anything
            ``requests.RequestException`` covers before status
            checking). Non-2xx status codes are not converted here; see
            :func:`_raise_for_status`.
    """
    try:
        return requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
            stream=stream,
            allow_redirects=allow_redirects,
        )
    except requests.RequestException as exc:
        raise VlrFetchError(f"failed to fetch {url}: {exc}") from exc


def reset_block_tracking() -> None:
    """Reset the consecutive HTTP 5xx response counter to zero.

    Called at the start of each scrape run (and directly by tests) so
    a previous run's 5xx responses cannot count toward another run's
    :data:`MAX_CONSECUTIVE_5XX` threshold.

    Args:
        Nothing.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    global _consecutive_5xx_responses
    _consecutive_5xx_responses = 0


def _raise_for_status(resp: requests.Response, url: str) -> None:
    """Raise on a non-2xx status and track consecutive HTTP 5xx errors.

    Shared status-check helper used by :func:`fetch_page` and
    :func:`fetch_robots_parser`: HTTP 403 and 429 raise
    :class:`VlrBlockedError` immediately, and consecutive HTTP 5xx
    responses are counted across the run. The counter resets on any
    2xx response and is checked against :data:`MAX_CONSECUTIVE_5XX`,
    raising :class:`VlrBlockedError` when the threshold is reached so
    the scrape stops instead of retrying every remaining page.

    Args:
        resp: The response whose status is being checked.
        url: The URL that was fetched, embedded in the error message to
            keep it identifiable.

    Returns:
        Nothing; returns normally for 2xx responses, resetting the
        consecutive-5xx counter.

    Raises:
        VlrBlockedError: If ``resp``'s status is 403 (forbidden) or
            429 (rate-limited), or if this response is an HTTP 5xx and
            it brings the consecutive-5xx count to
            :data:`MAX_CONSECUTIVE_5XX`: the caller must stop scraping
            rather than retry or work around it.
        VlrFetchError: If ``resp.raise_for_status()`` raises (a non-2xx
            status other than 403/429, e.g. 404, or a 5xx below the
            consecutive threshold).
    """
    global _consecutive_5xx_responses
    if resp.status_code in (403, 429):
        raise VlrBlockedError(
            f"failed to fetch {url}: HTTP {resp.status_code} "
            "(stopping immediately, no retry)"
        )
    if 200 <= resp.status_code < 300:
        reset_block_tracking()
        return
    if 500 <= resp.status_code < 600:
        _consecutive_5xx_responses += 1
        if _consecutive_5xx_responses >= MAX_CONSECUTIVE_5XX:
            raise VlrBlockedError(
                f"failed to fetch {url}: HTTP {resp.status_code} "
                f"({_consecutive_5xx_responses} consecutive 5xx "
                "responses; stopping immediately, no retry)"
            )
    try:
        resp.raise_for_status()
    except requests.HTTPError as exc:
        raise VlrFetchError(f"failed to fetch {url}: {exc}") from exc


def _db_kwargs(db_path: str | Path | None) -> dict:
    """Build the cache ``db_path`` keyword arguments for one call.

    Returns an empty dict when ``db_path`` is ``None`` so cache calls
    keep their exact pre-M47.1a call shape (no ``db_path=`` keyword at
    all), which matters for tests that monkeypatch the cache functions
    with one-argument fakes. Otherwise returns ``{"db_path": db_path}``.

    Args:
        db_path: Optional SQLite cache database path to forward, or
            ``None`` to use the cache module's default path.

    Returns:
        ``{}`` when ``db_path`` is ``None``, else
        ``{"db_path": db_path}``.

    Raises:
        Nothing.
    """
    if db_path is None:
        return {}
    return {"db_path": db_path}


def fetch_page(
    url: str,
    use_cache: bool = True,
    force_refresh: bool = False,
    *,
    db_path: str | Path | None = None,
) -> str:
    """Return the HTML of ``url``, using the local page cache.

    Checks ``cache.get_cached_page`` first unless ``force_refresh`` is
    True, otherwise fetches over HTTP with a real User-Agent header,
    raises :class:`VlrFetchError` on non-200/network failure, and
    stores the result in the cache (when ``use_cache``).

    Args:
        url: The absolute URL to fetch.
        use_cache: When ``True`` (the default), read from and write to
            the local page cache. When ``False``, always fetch over
            HTTP and never touch the cache.
        force_refresh: When ``True``, skip the cache read and always
            fetch over HTTP, even if ``use_cache`` is ``True`` (the
            result is still written back to the cache when
            ``use_cache`` is ``True``).
        db_path: Optional SQLite cache database path, keyword-only,
            forwarded to the page-cache reads and writes. ``None``
            (the default) uses ``scraper.cache``'s default path and
            omits the ``db_path`` keyword from those calls entirely.

    Returns:
        The page's HTML as a string.

    Raises:
        VlrFetchError: If the HTTP request fails (network error,
            timeout, or non-2xx status via ``raise_for_status``).
        VlrBlockedError: If vlr.gg returns HTTP 403 or 429, or if
            :data:`MAX_CONSECUTIVE_5XX` consecutive HTTP 5xx responses
            have now been seen; the caller must stop scraping
            immediately (not retry or work around).
        sqlite3.OperationalError: If the selected cache database cannot
            be opened or queried (propagated from the cache accessors).
    """
    db = _db_kwargs(db_path)
    if use_cache and not force_refresh:
        cached = get_cached_page(url, **db)
        if cached is not None:
            return cached
    resp = _http_get(url)
    _raise_for_status(resp, url)
    html = resp.text
    if use_cache:
        set_cached_page(url, html, **db)
    return html


def fetch_bytes(
    url: str,
    *,
    max_bytes: int | None = None,
) -> tuple[bytes, str]:
    """Fetch a binary resource and return its body and Content-Type.

    Used for image downloads (team logos) where the page cache and HTML
    decoding are inappropriate. The request uses the standard scraper
    ``USER_AGENT`` header and ``REQUEST_TIMEOUT`` via :func:`_http_get`,
    and status handling goes through :func:`_raise_for_status` so
    403/429 and repeated 5xx responses stop the caller immediately.
    Redirects are never followed (``allow_redirects=False``): a 3xx
    response surfaces as a :class:`VlrFetchError` instead of letting a
    redirect point the fetch at another host.

    When ``max_bytes`` is set the response is streamed
    (``stream=True``): a declared ``Content-Length`` above the cap is
    rejected before reading any body, and the body is read in chunks
    via ``iter_content`` stopping as soon as more than ``max_bytes``
    have arrived (raising :class:`VlrFetchError`). The response is
    always closed. When ``max_bytes`` is ``None`` the body is read in
    full as before (the response is still closed).

    Args:
        url: The absolute URL to GET.
        max_bytes: Optional inclusive upper bound on the response body
            size in bytes. ``None`` (the default) keeps the buffered
            read with no size cap.

    Returns:
        A ``(body, content_type)`` tuple: the raw response body bytes
        and the ``Content-Type`` header value (an empty string when the
        response carries no Content-Type header).

    Raises:
        VlrFetchError: If the HTTP request fails at the transport level
            (network error or timeout), the response returns a non-2xx
            status other than 403/429 (e.g. HTTP 404 or an unfollowed
            3xx redirect), streaming the body fails, or the body would
            exceed ``max_bytes`` (message ``response too large``).
        VlrBlockedError: If the response returns HTTP 403 or 429, or if
            :data:`MAX_CONSECUTIVE_5XX` consecutive HTTP 5xx responses
            have now been seen; the caller must stop immediately and
            not retry.
    """
    if max_bytes is None:
        resp = _http_get(url, allow_redirects=False)
        try:
            _raise_for_status(resp, url)
            if not 200 <= resp.status_code < 300:
                raise VlrFetchError(
                    f"failed to fetch {url}: HTTP {resp.status_code}"
                )
            content_type = resp.headers.get("Content-Type", "") or ""
            return resp.content, content_type
        finally:
            resp.close()
    resp = _http_get(url, stream=True, allow_redirects=False)
    try:
        _raise_for_status(resp, url)
        if not 200 <= resp.status_code < 300:
            raise VlrFetchError(
                f"failed to fetch {url}: HTTP {resp.status_code}"
            )
        content_type = resp.headers.get("Content-Type", "") or ""
        declared = resp.headers.get("Content-Length")
        if declared is not None:
            try:
                declared_size = int(declared)
            except (TypeError, ValueError):
                declared_size = None
            if declared_size is not None and declared_size > max_bytes:
                raise VlrFetchError("response too large")
        body = bytearray()
        try:
            for chunk in resp.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                body.extend(chunk)
                if len(body) > max_bytes:
                    raise VlrFetchError("response too large")
        except requests.RequestException as exc:
            raise VlrFetchError(
                f"failed to fetch {url}: {exc}"
            ) from exc
        return bytes(body), content_type
    finally:
        resp.close()


# --------------------------------------------------------------------------
# Robots.txt (driver boundary)
# --------------------------------------------------------------------------
#
# The robots check lives one level up from fetch_page — it is a property of
# the CLI entry point (scrape.py), not of the page-fetch layer. Wiring it
# into fetch_page itself would fetch robots.txt on every cache miss and break
# the exact ``requests.get`` call-count assertions in tests/test_vlr.py, plus
# raise a recursion question (checking robots permission to fetch robots.txt).
# These are the reusable primitives: the CLI driver checks each event URL up
# front, and get_matches_from_event gates every individual match page against
# the same parser when one is passed in.


def _allow_all_parser() -> RobotFileParser:
    """Build the allow-all parser used when robots.txt cannot be read.

    Returns a fresh :class:`RobotFileParser` whose ``parse([])`` call
    marks it checked with no rules, so :meth:`RobotFileParser.can_fetch`
    returns ``True`` for every URL. (An *unparsed* ``RobotFileParser``
    conservatively denies everything, which would wrongly block the
    whole run.) Shared by the "404 no robots.txt published" and "other
    4xx" branches of :func:`fetch_robots_parser` so the allow-all
    construction lives in exactly one place.

    Returns:
        A parsed, empty :class:`RobotFileParser`.

    Raises:
        Nothing.
    """
    parser = RobotFileParser()
    # parse([]) sets last_checked: an unparsed RobotFileParser
    # conservatively denies everything (mirroring urllib.robotparser's
    # own read(), which treats a missing file as allow-all).
    parser.parse([])
    return parser


def fetch_robots_parser() -> RobotFileParser:
    """Fetch vlr.gg's robots.txt and return a parsed ``RobotFileParser``.

    Fetches ``ROBOTS_URL`` over HTTP (via :func:`_http_get`) rather than
    through :func:`fetch_page`, so the robots fetch never touches the
    page cache and never affects any existing fetch-page call-count
    assertion. The response body is fed to a fresh
    :class:`RobotFileParser` via :meth:`RobotFileParser.parse`, which
    populates its allow/disallow rules for subsequent
    :meth:`RobotFileParser.can_fetch` checks. Rules are matched under
    ``ROBOTS_USER_AGENT``, the scraper's explicit bot token.

    Status handling mirrors ``urllib.robotparser.RobotFileParser.read``
    's four-way mapping (verified against CPython 3.10's
    ``Lib/urllib/robotparser.py`` — this mapping is undocumented public
    behavior, so it should be re-verified on major Python upgrades),
    except that HTTP 403 and 429 are a hard stop (M47.1a addendum):

    - ``2xx``: the body is parsed into rules normally.
    - ``403``/``429`` (forbidden or rate-limited):
      :class:`VlrBlockedError` is raised immediately with no retry,
      so the scrape stops before any event or match page is fetched.
    - ``401`` (the file exists but we may not read it): the fetch is
      retried once, since a transient WAF/bot-detection blip on this
      single auxiliary request must not be accepted as authoritative;
      if the retry also returns ``401``, disallow-all — a parser whose
      ``can_fetch`` always returns ``False``, matching ``read()``'s
      handling of this status rather than aborting the run. A
      confirmed 401 disallow-all is logged prominently, because it is
      an HTTP error status, not a published ``Disallow: /`` rule.
    - ``404`` (no robots.txt published) and any other ``4xx`` (except
      401/403/429, e.g. 410 gone): allow-all — an empty parser whose
      ``can_fetch`` always returns ``True`` (see
      :func:`_allow_all_parser`). A site that simply does not publish a
      robots.txt must not make the whole scrape run abort while the
      event/match pages may still be perfectly fetchable.
    - ``5xx``/network failure: fatal (``VlrFetchError``) — deliberately
      stricter than ``read()``, which silently disallow-alls on a 5xx;
      a server error on the robots endpoint fails loudly rather than
      silently skipping every event with a misleading "robots.txt
      disallows" message. Repeated 5xx responses raise
      :class:`VlrBlockedError` via :func:`_raise_for_status`.

    Returns:
        A parsed :class:`RobotFileParser` for vlr.gg's robots.txt; an
        allow-all parser for ``404``/other ``4xx``; a disallow-all
        parser for a confirmed ``401`` (after one retry).

    Raises:
        VlrBlockedError: If robots.txt returns HTTP 403 or 429 (no
            retry), or if :data:`MAX_CONSECUTIVE_5XX` consecutive HTTP
            5xx responses have been seen.
        VlrFetchError: If the HTTP request fails at the transport level
            (network error or timeout), or the response is a ``5xx``
            below the consecutive threshold.
    """
    resp = _http_get(ROBOTS_URL)
    if resp.status_code in (403, 429):
        # vlr.gg blocked or rate-limited us on the first request of the
        # run: stop at once, with no retry (M47.1a addendum).
        raise VlrBlockedError(
            f"failed to fetch {ROBOTS_URL}: HTTP {resp.status_code} "
            "(stopping immediately, no retry)"
        )
    if resp.status_code == 401:
        # The file exists but we are not authorised to read it. A
        # transient WAF/bot-detection blip on this single request must
        # not be accepted as authoritative: retry once. A 403/429 on
        # the retry is still a block and stops immediately.
        resp = _http_get(ROBOTS_URL)
        if resp.status_code in (403, 429):
            raise VlrBlockedError(
                f"failed to fetch {ROBOTS_URL}: HTTP {resp.status_code} "
                "(stopping immediately, no retry)"
            )
        if resp.status_code == 401:
            # Confirmed on retry: disallow-all, matching read()'s
            # handling of this status rather than aborting the run.
            # can_fetch checks disallow_all first, before any rule
            # matching, so no parse() call is needed. Log prominently
            # that this came from an HTTP error status rather than a
            # published rule, so an operator can distinguish "the site
            # says no" from "the robots fetch had a hiccup".
            logger.warning(
                "robots.txt returned 401 on both attempts; treating every "
                "URL as disallowed (this is an HTTP error status, not a "
                "published Disallow rule)"
            )
            parser = RobotFileParser()
            parser.disallow_all = True
            return parser
    if 400 <= resp.status_code < 500:
        # 404 (no robots.txt published), 410 (gone), ...: read() maps
        # all of these to allow-all — the dedicated 404 branch was
        # merged into this general 4xx branch in round-5 because the
        # two constructed identical allow-all parsers, so the split was
        # pure duplication.
        return _allow_all_parser()
    # 2xx: parse the body. 5xx: fatal — see the docstring's status table
    # for why this is deliberately stricter than read()'s silent
    # disallow-all.
    _raise_for_status(resp, ROBOTS_URL)
    parser = RobotFileParser()
    parser.parse(resp.text.splitlines())
    return parser


def assert_allowed(url: str, rp: RobotFileParser | None = None) -> None:
    """Assert that a URL is permitted by vlr.gg's robots.txt.

    When ``rp`` is ``None`` (the default), the robots file is fetched and
    parsed first via :func:`fetch_robots_parser`; callers that already
    fetched it once (e.g. ``scrape.main``, which checks every configured
    event URL against a single parser) pass it in to avoid N fetches of
    the same file.

    Args:
        url: The absolute URL to check, e.g. an event matches page from
            ``config.ACTIVE.event_urls``. Permission is checked at this
            URL's granularity (typically a path prefix, e.g. an
            ``/event/`` page); the CLI checks each configured event URL,
            not every individual match URL discovered from it.
        rp: An already-parsed :class:`RobotFileParser` to check against.
            ``None`` fetches a fresh one via
            :func:`fetch_robots_parser` (see Raises).

    Returns:
        Nothing; returns normally when
        ``rp.can_fetch(ROBOTS_USER_AGENT, url)`` is ``True`` (including
        the default-allow case where the robots file has no rule matching
        the URL). Robots rules are matched under ``ROBOTS_USER_AGENT``,
        the scraper's explicit bot token, rather than the browser-
        spoofing ``USER_AGENT`` string: ``RobotFileParser`` only matches
        the token before the first ``/``, so a targeted
        ``User-agent: <botname>`` block could never match ``Mozilla/...``.

    Raises:
        VlrRobotsError: If ``rp.can_fetch(ROBOTS_USER_AGENT, url)`` is
            ``False`` — the URL is disallowed and must not be fetched.
        VlrFetchError: If ``rp`` was ``None`` and the robots.txt fetch
            itself failed (propagated from :func:`fetch_robots_parser`).
    """
    if rp is None:
        rp = fetch_robots_parser()
    if not rp.can_fetch(ROBOTS_USER_AGENT, url):
        raise VlrRobotsError(f"robots.txt disallows fetching {url}")


# --------------------------------------------------------------------------
# Parsing (pure, no I/O)
# --------------------------------------------------------------------------


def _parse_series_stage(header) -> str | None:
    """Extract the whitespace-normalised series-stage label.

    Reads the match header's ``.match-header-event-series`` element
    (e.g. ``"Playoffs: Grand Final"``), used by the veto models for
    the M47.1d Bo5 Grand Final actor order. Kept free of ``utils/``
    imports: only the labelled text is stored.

    Args:
        header: The ``div.match-header`` BeautifulSoup ``Tag`` of a
            match page.

    Returns:
        The element's text with internal whitespace runs collapsed to
        single spaces and the ends stripped, or ``None`` when the
        element is missing or its normalised text is empty.

    Raises:
        Nothing; missing elements are treated as soft-missing.
    """
    el = header.select_one(".match-header-event-series")
    if el is None:
        return None
    return " ".join(el.get_text().split()) or None


def _parse_event_id(event_el) -> int | None:
    """Extract the numeric event id from a match header event link.

    Reads the ``href`` of the ``.match-header-event`` anchor (e.g.
    ``/event/2976/vct-2026-emea-stage-2/group-stage``) and matches it
    against ``^/event/(\\d+)/``. Kept free of ``utils/`` imports:
    only the integer id is stored.

    Args:
        event_el: The ``.match-header-event`` BeautifulSoup ``Tag`` of
            a match page.

    Returns:
        The event id as an ``int``, or ``None`` when the anchor has no
        ``href`` or its href does not match the event-path pattern.
        This is a soft miss and never raises.
    """
    href = event_el.get("href") if event_el is not None else None
    if not href:
        return None
    match = _EVENT_ID_RE.match(href)
    if match is None:
        return None
    return int(match.group(1))


def _parse_map_blocks(
    soup: BeautifulSoup,
    team1: Team,
    team2: Team,
    *,
    tolerant: bool,
    match_id: str,
) -> list[MapResult]:
    """Parse all played map blocks on a match page.

    Walks every ``.vm-stats-game`` element in document order, skipping
    blocks without a ``.vm-stats-game-header`` (the "All Maps"
    overview block) and placeholder blocks whose map name is ``TBD``.

    Args:
        soup: The parsed match-page soup.
        team1: The match's team1, forwarded to :func:`_parse_map`.
        team2: The match's team2, forwarded to :func:`_parse_map`.
        tolerant: When ``False``, a map-block data error propagates
            from :func:`_parse_map`. When ``True``, a
            :class:`VlrMapDataError` on one block is logged as a
            WARNING (with the match id, block index, raw map name and
            reason) and that block is dropped while the remaining
            blocks are kept.
        match_id: The match id, used only in the tolerant WARNING.

    Returns:
        The parsed :class:`scraper.models.MapResult` list, in document
        order, with placeholder ``TBD`` blocks skipped.

    Raises:
        VlrMapDataError: If ``tolerant`` is ``False`` and a block's
            data is invalid (propagated from :func:`_parse_map`).
        VlrParseError: If any block has a structural failure (no map
            name, a bad ``.ovw-table`` count, a nameless player row),
            propagated from :func:`_parse_map` even in tolerant mode.
    """
    maps: list[MapResult] = []
    for index, game_el in enumerate(soup.select(".vm-stats-game")):
        if game_el.select_one(".vm-stats-game-header") is None:
            continue
        try:
            map_result = _parse_map(game_el, team1, team2)
        except VlrMapDataError as exc:
            if not tolerant:
                raise
            header_el = game_el.select_one(".vm-stats-game-header")
            map_span = header_el.select_one(".map div span")
            raw_name = ""
            if map_span is not None:
                direct = map_span.find(string=True, recursive=False)
                raw_name = direct.strip() if direct else ""
            logger.warning(
                "match %s: dropped invalid map block %d (%r) on a "
                "final page: %s",
                match_id,
                index,
                raw_name,
                exc,
            )
            continue
        if map_result.map_name.strip().upper() == "TBD":
            continue
        maps.append(map_result)
    return maps


def parse_match(
    html: str,
    url: str,
    *,
    tolerate_final_map_errors: bool = False,
) -> Match:
    """Parse a vlr.gg match page HTML string into a :class:`Match`.

    Pure function: does no network I/O, so it can be run against saved
    HTML fixtures in tests. Extracts the event name, both teams, the
    scheduled/played date, match status (``"completed"``/``"live"``/
    ``"upcoming"``), best-of format (an explicit ``Bo<N>`` note wins;
    otherwise an ``"N Maps"`` note, e.g. ``"2 Maps"``, sets
    ``"Bo<N>"``), overall scores, the list of
    per-map results (skipping the "All Maps" overview block and any
    placeholder ``"TBD"`` maps rendered for upcoming matches) — each
    map now also carrying its per-player stats
    (``MapResult.player_stats``), agent-pick summary
    (``MapResult.agent_picks``) parsed from the map's ``.ovw-table``
    blocks, and its attack/defense half-split round counts
    (``MapResult.team{1,2}_{first,second}_half_rounds`` and
    ``MapResult.team{1,2}_{atk,def}_rounds``) parsed from the
    header's per-team ``mod-t``/``mod-ct``/``mod-ot`` spans — the
    ordered ban/pick/decider veto sequence parsed
    from the page's veto ``.match-header-note`` element among any extra
    header notes (see :func:`_select_veto_actions` and
    :func:`_parse_veto_note`), and the normalised series-stage label
    from the ``.match-header-event-series`` element (see
    :func:`_parse_series_stage`; ``None`` when absent), and the numeric
    event id from the ``.match-header-event`` link href (see
    :func:`_parse_event_id`; ``None`` when absent or unmatched).

    Final-page tolerance is strictly opt-in: the map loop is always
    strict first, and only when the caller passes
    ``tolerate_final_map_errors=True`` AND the page is a finished
    result — ``status == "completed"``, the first header note is
    exactly ``final``, and both series scores parsed — does a
    :class:`VlrMapDataError` trigger a tolerant retry that drops the
    invalid map blocks (with a WARNING each) and keeps the rest. A
    series-score-only recovered page yields a completed match with
    ``maps == []``. By default (``False``) the original exception
    propagates, exactly as before task 156, so live scrapes and a
    layout change still fail loudly. A page with no winner span, no
    ``live`` note, a ``final`` note, both scores parsed, a drawn score
    ``N:N`` (``N > 0``) and ``best_of == "Bo2"`` is a drawn Bo2 series
    and is marked ``completed`` (a non-Bo2 1:1, a 0:0 or an
    unequal-score final without a winner span stays ``upcoming``,
    e.g. a BYE). Forfeit pages (note ``forfeited by ...``) never enter
    tolerant mode.

    Args:
        html: The full HTML of a vlr.gg match page.
        url: The URL the HTML was fetched from. Used to derive
            ``match_id`` (via :func:`extract_match_id`) and stored
            verbatim on the returned ``Match``.
        tolerate_final_map_errors: Keyword-only; when ``True``, allow
            a final page's invalid (``VlrMapDataError``) map blocks to
            be dropped with a WARNING instead of failing the parse.
            Defaults to ``False`` (strict, exact pre-156 behaviour).
            Only the offline tier-2 cache backfill opts in.

    Returns:
        The parsed :class:`scraper.models.Match`, including a
        ``veto_actions`` list (empty when the page has no veto note,
        e.g. upcoming matches, when the veto-like note's phrasing is
        unrecognized, or when more than one veto note is present; admin
        notes are skipped — see Raises) and a
        ``series_stage`` label (``None`` when the
        ``.match-header-event-series`` element is absent or empty) and
        an ``event_id`` (``None`` when the event link href is absent
        or does not match ``^/event/(\\d+)/``).

    Raises:
        VlrParseError: If ``url`` is not a parseable match URL, or if
            any expected element is missing from ``html`` — no
            ``div.match-header``, no ``.match-header-event`` (and no
            fallback event slug), fewer than two
            ``.match-header-link`` team elements, or a per-map block
            with no map name. A :class:`VlrMapDataError` (invalid map
            data: illegal score, broken half-split invariant, or a
            winner that contradicts the scores) propagates unless the
            caller passed ``tolerate_final_map_errors=True`` and the
            page is a finished ``final`` result with both series
            scores parsed, in which case only the invalid map blocks
            are dropped. Structural map-block errors still propagate
            even on a final page, and forfeit pages keep raising.
            Unrecognized veto-note phrasing does
            *not* raise here: :func:`_parse_veto_note` still fails
            loudly on it at the unit level, but
            :func:`_select_veto_actions` catches that error, logs a
            warning, and leaves ``veto_actions`` empty — the same
            state as a match with no note (as does finding more than
            one veto note; non-veto admin notes are skipped with an
            INFO log) — so one match's note can never abort the whole
            event fetch via :func:`get_matches_from_event`.
    """
    soup = BeautifulSoup(html, "lxml")
    header = soup.select_one("div.match-header")
    if header is None:
        raise VlrParseError('no <div class="match-header"> found; is this a match page?')

    match_id = extract_match_id(url)

    # Event name.
    event_el = header.select_one(".match-header-event")
    if event_el is None:
        raise VlrParseError("no .match-header-event element found")
    name_el = event_el.select_one("div > div")
    event_name = name_el.get_text(strip=True) if name_el is not None else ""
    if not event_name:
        # Fall back to the event slug from the href, e.g. /event/2976/<slug>/...
        event_name = (event_el.get("href") or "").rsplit("/", 1)[-1].replace("-", " ")
    if not event_name:
        raise VlrParseError("could not determine event name from match header")

    # Teams (document order: team1 is mod-1/left, team2 is mod-2/right).
    team_els = header.select(".match-header-link")
    if len(team_els) < 2:
        raise VlrParseError(f"expected 2 team links in match header, found {len(team_els)}")
    team1 = _parse_team(team_els[0])
    team2 = _parse_team(team_els[1])

    # Date: naive UTC string from data-utc-ts, e.g. "2026-07-15 11:00:00".
    date_el = header.select_one(".match-header-date")
    utc_el = date_el.find(attrs={"data-utc-ts": True}) if date_el is not None else None
    date = None
    if utc_el is not None:
        try:
            date = datetime.fromisoformat(utc_el["data-utc-ts"].strip())
        except ValueError:
            date = None

    # Notes: [status ("final" | countdown), ..., best_of ("Bo3")].
    notes = [
        n.get_text(strip=True)
        for n in header.select(".match-header-vs-score .match-header-vs-note")
    ]
    best_of = next((n for n in reversed(notes) if _BO_RE.fullmatch(n)), None)
    if best_of is None:
        for note in reversed(notes):
            maps_note = _MAPS_NOTE_RE.fullmatch(note)
            if maps_note is not None:
                best_of = f"Bo{maps_note.group(1)}"
                break
    status_note = notes[0].lower() if notes else ""

    # Status + scores. The displayed score is always team1:team2 from
    # left to right, so the numeric spans in DOM order map directly to
    # (team1_score, team2_score) regardless of winner/loser labels.
    score_spans = header.select(".match-header-vs-score .sp-hide span")
    numeric_scores = [
        s.get_text(strip=True)
        for s in score_spans
        if s.get_text(strip=True).isdigit()
    ]
    team1_score = (
        _parse_int(numeric_scores[0]) if len(numeric_scores) >= 1 else None
    )
    team2_score = (
        _parse_int(numeric_scores[1]) if len(numeric_scores) >= 2 else None
    )
    if header.select_one(".match-header-vs-score-winner") is not None:
        status = "completed"
    elif "live" in status_note:
        status = "live"
    elif (
        status_note == "final"
        and best_of == "Bo2"
        and team1_score is not None
        and team2_score is not None
        and team1_score == team2_score
        and team1_score > 0
    ):
        status = "completed"
    else:
        status = "upcoming"

    # Per-map results: strict first, tolerant retry on a finished page.
    try:
        maps = _parse_map_blocks(
            soup, team1, team2, tolerant=False, match_id=match_id
        )
    except VlrMapDataError:
        if not (
            tolerate_final_map_errors
            and status == "completed"
            and status_note == "final"
            and team1_score is not None
            and team2_score is not None
        ):
            raise
        maps = _parse_map_blocks(
            soup, team1, team2, tolerant=True, match_id=match_id
        )

    # Veto log: free text in a .match-header-note element, a direct
    # child of div.match-header. Most completed matches render it;
    # upcoming matches (and a few completed ones, e.g.
    # match_page_single_ot.html) have no such element at all. Per M54,
    # pages may also carry admin notes such as "Map 3 stats are
    # incomplete due to lobby remake." before (or after) the veto note,
    # so every header note is collected and _select_veto_actions picks
    # the single veto note, skipping admin notes with an INFO log.
    # _parse_veto_note raises VlrParseError on unrecognized phrasing
    # rather than silently dropping an action; that error is caught
    # there (not propagated) so one match's unrecognized note can never
    # discard every other match already parsed from the same event
    # fetch via get_matches_from_event. The veto data is left empty —
    # the same state as a match with no note element — and the failure
    # is logged loudly rather than being silent.
    note_texts = [
        el.get_text(strip=True)
        for el in header.select(".match-header-note")
    ]
    veto_actions = _select_veto_actions(note_texts, match_id, url)

    return Match(
        match_id=match_id,
        url=url,
        event_name=event_name,
        date=date,
        team1=team1,
        team2=team2,
        team1_score=team1_score,
        team2_score=team2_score,
        best_of=best_of,
        maps=maps,
        veto_actions=veto_actions,
        status=status,
        series_stage=_parse_series_stage(header),
        event_id=_parse_event_id(event_el),
    )


@dataclass(frozen=True)
class ListingItem:
    """One match card parsed from an event listing page (P42 D15).

    Attributes:
        url: The relative match href exactly as ``parse_event_match_links``
            returns it (e.g. ``/800951/qt-dig-vs-gen-g-...``).
        match_id: The numeric vlr.gg match id parsed from ``url``.
        fingerprint: A SHA-256 hex digest over the card's stable fields,
            or ``None`` when any required field could not be extracted
            (meaning "unknown -> fetch").
    """

    url: str
    match_id: str
    fingerprint: str | None


def _normalized_text(element) -> str:
    """Return an element's whitespace-normalised text, or ``""``.

    Args:
        element: A BeautifulSoup tag, or ``None``.

    Returns:
        The element's text with every whitespace run collapsed to one
        space and leading/trailing whitespace stripped; ``""`` when the
        element is ``None``.

    Raises:
        Nothing for a valid BeautifulSoup tag or ``None``.
    """
    if element is None:
        return ""
    return " ".join(element.get_text(" ", strip=True).split())


def _listing_fingerprint(card) -> str | None:
    """Compute the stable-field fingerprint of one event-listing card.

    The fingerprint is a SHA-256 hex digest over a canonical JSON list
    of the card's stable fields: both team-name texts, the match time,
    the nearest preceding ``wf-label mod-large`` date header, the
    ``.ml-status`` text, ``.match-item-event-series`` and
    ``.match-item-event``. Countdown/ETA text (``.ml-eta`` /
    ``.match-item-eta``), scores and VOD links are excluded because
    they change on every fetch. Any missing or empty required field
    returns ``None`` (unknown -> fetch).

    Args:
        card: A BeautifulSoup tag for one
            ``a.wf-module-item.match-item`` card.

    Returns:
        The 64-character hex fingerprint, or ``None`` when a required
        field is missing or empty.

    Raises:
        Nothing; malformed cards degrade to ``None``.
    """
    team_elements = card.select(".match-item-vs-team-name")
    if len(team_elements) != 2:
        return None
    fields: list[str] = []
    for element in team_elements:
        text = _normalized_text(element)
        if not text:
            return None
        fields.append(text)
    time_text = _normalized_text(card.select_one(".match-item-time"))
    if not time_text:
        return None
    fields.append(time_text)
    date_label = card.find_previous(
        lambda tag: tag.name
        and "wf-label" in (tag.get("class") or [])
        and "mod-large" in (tag.get("class") or [])
    )
    date_text = _normalized_text(date_label)
    if not date_text:
        return None
    fields.append(date_text)
    for selector in (
        ".ml-status",
        ".match-item-event-series",
        ".match-item-event",
    ):
        text = _normalized_text(card.select_one(selector))
        if not text:
            return None
        fields.append(text)
    canonical = json.dumps(
        fields, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_event_listing_items(html: str) -> list[ListingItem]:
    """Parse event listing cards into links with fingerprints (D15).

    Uses the same ``a.wf-module-item.match-item`` selector, relative
    href filter and first-occurrence de-duplication as
    :func:`parse_event_match_links`, so the returned items carry the
    same links in the same order.

    Args:
        html: The full HTML of a vlr.gg event matches page.

    Returns:
        A list of :class:`ListingItem`, one per unique match link in
        page order. An empty list means no matches are listed.

    Raises:
        Nothing; a card missing any fingerprint field gets
        ``fingerprint=None``.
    """
    soup = BeautifulSoup(html, "lxml")
    items: list[ListingItem] = []
    seen: set[str] = set()
    for card in soup.select("a.wf-module-item.match-item"):
        href = card.get("href")
        if not href or not href.startswith("/") or href in seen:
            continue
        seen.add(href)
        try:
            match_id = extract_match_id(href)
        except VlrParseError:
            match_id = ""
        items.append(
            ListingItem(
                url=href,
                match_id=match_id,
                fingerprint=_listing_fingerprint(card),
            )
        )
    return items


def parse_event_match_links(html: str) -> list[str]:
    """Extract the list of match URLs from an event's matches page.

    Pure function: does no network I/O, so it can be run against saved
    HTML fixtures in tests.

    Args:
        html: The full HTML of a vlr.gg event matches page.

    Returns:
        Relative match URLs (e.g.
        ``/712833/fnatic-vs-team-heretics-...``) in page order, with
        duplicates removed (first occurrence kept). An empty list if
        no match links are found — this is not treated as an error,
        since an event with no matches yet is a valid state.
    """
    soup = BeautifulSoup(html, "lxml")
    links: list[str] = []
    seen = set()
    for a in soup.select("a.wf-module-item.match-item"):
        href = a.get("href")
        if href and href.startswith("/") and href not in seen:
            seen.add(href)
            links.append(href)
    return links


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def get_match(
    url: str,
    use_cache: bool = True,
    *,
    db_path: str | Path | None = None,
) -> Match:
    """Fetch (or load from cache) and parse a single match.

    Checks the parsed-match cache first (keyed by match id); on a
    miss, fetches the page HTML (:func:`fetch_page`), parses it
    (:func:`parse_match`), and stores the result in the match cache
    before returning it.

    Args:
        url: The vlr.gg match page URL to fetch and parse.
        use_cache: When ``True`` (the default), read from and write to
            both the page cache and the parsed-match cache. When
            ``False``, always fetch and parse fresh and never touch
            either cache.
        db_path: Optional SQLite cache database path, keyword-only,
            forwarded to the match-cache reads/writes and to
            :func:`fetch_page`. ``None`` (the default) uses the cache
            module's default path and omits the ``db_path`` keyword
            from those calls entirely.

    Returns:
        The parsed :class:`scraper.models.Match`, either from cache or
        freshly fetched.

    Raises:
        VlrParseError: If ``url`` is not a parseable match URL, or if
            the fetched page is missing expected structure
            (propagated from :func:`extract_match_id` /
            :func:`parse_match`). Unrecognized veto-note phrasing is
            not one of these cases: ``parse_match`` catches it
            internally, logs a warning, and leaves
            ``Match.veto_actions`` empty.
        VlrFetchError: If fetching the page over HTTP fails
            (propagated from :func:`fetch_page`).
        VlrBlockedError: If vlr.gg returns HTTP 403 or 429, or if
            :data:`MAX_CONSECUTIVE_5XX` consecutive 5xx responses have
            been seen (propagated from :func:`fetch_page`); callers
            must stop.
        IllegalScoreError: If a cached row for the match deserializes
            to an illegal final map score (propagated from
            :func:`cache.get_cached_match`; a ``ValueError`` subclass,
            so callers catching ``ValueError`` still see it). The same
            failure on a freshly fetched page is raised as
            :class:`VlrParseError` instead (via :func:`_parse_map`).
        sqlite3.OperationalError: If the selected cache database cannot
            be opened or queried (propagated from the cache accessors).
    """
    db = _db_kwargs(db_path)
    match_id = extract_match_id(url)
    if use_cache:
        cached = get_cached_match(match_id, **db)
        if cached is not None:
            return cached
    html = fetch_page(url, use_cache=use_cache, **db)
    match = parse_match(html, url)
    if use_cache:
        set_cached_match(match, **db)
    return match


@dataclass(frozen=True)
class ReparseSummary:
    """Outcome of :func:`reparse_cached_matches` (M43a backfill).

    Attributes:
        reparsed: Number of cached matches re-parsed from their cached
            page HTML and written back with player IDs.
        missing_page: Number of cached matches whose page HTML is not
            in the page cache (left untouched; their player IDs stay
            ``None``).
        failed: Number of cached matches that failed re-parsing (a
            corrupt cached row or an unparseable page); their rows are
            left untouched.
        failed_ids: The match ids that failed, sorted.
        recovered: With ``include_unmatched=True``, the number of
            cached match-page URLs that had no ``matches`` row and
            parsed successfully (a new row was written). ``0`` in
            default mode.
        unmatched_failed: With ``include_unmatched=True``, the number
            of unmatched cached match-page URLs that failed to parse
            (``RECOVERABLE_EXCEPTIONS``). ``0`` in default mode.
        unmatched_failed_urls: The unmatched page URLs that failed,
            sorted. Empty in default mode.
        skipped_non_match: With ``include_unmatched=True``, the number
            of cached page URLs that are not match pages
            (``extract_match_id`` raised) and were skipped. ``0`` in
            default mode.
    """

    reparsed: int
    missing_page: int
    failed: int
    failed_ids: tuple[str, ...]
    recovered: int = 0
    unmatched_failed: int = 0
    unmatched_failed_urls: tuple[str, ...] = ()
    skipped_non_match: int = 0


def reparse_cached_matches(
    db_path: str | None = None,
    *,
    include_unmatched: bool = False,
    tolerate_final_map_errors: bool = False,
) -> ReparseSummary:
    """Re-parse every cached match from its cached page HTML (M43a).

    Offline backfill for the player-ID column: a normal ``scrape``
    returns the cached parsed ``Match`` before touching HTML
    (:func:`get_match`), so rows cached before M43a would keep
    ``player_id=None`` forever. This walks every cached match id,
    loads the raw page from the page cache, and re-runs
    :func:`parse_match` to populate ``player_id``, then overwrites the
    cached match. It never calls :func:`fetch_page` and never touches
    the network.

    With ``include_unmatched=True`` an additional pass (after the
    existing-row loop) walks every cached page URL in
    :func:`scraper.cache.list_cached_page_urls`, skips URLs that are
    not match pages and ids that already have a ``matches`` row, and
    parses the rest. A successful parse writes a new row via
    :func:`scraper.cache.set_cached_match` and counts in
    ``recovered``; a parse failure is recorded in
    ``unmatched_failed_urls``. Default mode (``False``) leaves page-only
    entries untouched and is identical to the pre-task-156 behaviour.

    Both loops call :func:`parse_match` strictly by default. Passing
    ``tolerate_final_map_errors=True`` forwards the opt-in final-page
    tolerance to both loops (used only by the offline tier-2 backfill);
    live pipeline runs leave it ``False``.

    Args:
        db_path: Path to the SQLite cache database, forwarded to every
            :func:`scraper.cache` accessor. ``None`` uses the cache's
            default path.
        include_unmatched: Keyword-only; when ``True``, also recover
            cached match-page URLs that have no ``matches`` row yet.
        tolerate_final_map_errors: Keyword-only; when ``True``, pass
            ``tolerate_final_map_errors=True`` to :func:`parse_match`
            in both the existing-row and unmatched-page loops so
            invalid map blocks on final pages are dropped instead of
            failing the parse. Defaults to ``False`` (strict).

    Returns:
        A :class:`ReparseSummary` with the counts and the sorted
        ``failed_ids`` (plus the unmatched-pass counts).

    Raises:
        sqlite3.OperationalError: If the cache database cannot be
            opened or queried (propagated from the cache accessors).
    """
    reparsed = 0
    missing_page = 0
    failed: list[str] = []
    known_ids = list_cached_match_ids(db_path)
    for match_id in known_ids:
        try:
            cached = get_cached_match(match_id, db_path)
        except IllegalScoreError:
            failed.append(match_id)
            continue
        if cached is None:
            failed.append(match_id)
            continue
        html = get_cached_page(cached.url, db_path)
        if html is None:
            missing_page += 1
            continue
        try:
            new_match = parse_match(
                html,
                cached.url,
                tolerate_final_map_errors=tolerate_final_map_errors,
            )
        except RECOVERABLE_EXCEPTIONS:
            failed.append(match_id)
            continue
        set_cached_match(new_match, db_path)
        reparsed += 1

    recovered = 0
    unmatched_failed: list[str] = []
    skipped_non_match = 0
    if include_unmatched:
        known = set(known_ids)
        for page_url in list_cached_page_urls(db_path):
            try:
                match_id = extract_match_id(page_url)
            except VlrParseError:
                skipped_non_match += 1
                continue
            if match_id in known:
                continue
            html = get_cached_page(page_url, db_path)
            if html is None:
                continue
            try:
                new_match = parse_match(
                    html,
                    page_url,
                    tolerate_final_map_errors=(
                        tolerate_final_map_errors
                    ),
                )
            except RECOVERABLE_EXCEPTIONS:
                unmatched_failed.append(page_url)
                continue
            set_cached_match(new_match, db_path)
            known.add(match_id)
            recovered += 1

    return ReparseSummary(
        reparsed=reparsed,
        missing_page=missing_page,
        failed=len(failed),
        failed_ids=tuple(sorted(failed)),
        recovered=recovered,
        unmatched_failed=len(unmatched_failed),
        unmatched_failed_urls=tuple(sorted(unmatched_failed)),
        skipped_non_match=skipped_non_match,
    )


def _record_match_skip(
    url: str,
    exc: Exception,
    failed_matches: list[str] | None,
) -> None:
    """Log a per-match fetch/parse failure and record the skipped URL.

    Shared by every per-match isolation site in
    :func:`get_matches_from_event` (the cached fast path and the
    uncached fetch path) so the log wording and the skipped-URL
    bookkeeping live in exactly one place — a future change to either
    cannot silently diverge between the cached and uncached paths.

    Args:
        url: The match URL that failed to fetch or parse.
        exc: The exception that caused the failure (a member of
            ``RECOVERABLE_EXCEPTIONS``).
        failed_matches: An optional list the URL is appended to when
            given, mirroring :func:`get_matches_from_event`'s
            ``robots_skipped`` collection so the caller's summary and
            exit code can surface per-match fetch/parse failures;
            ``None`` means log only.

    Returns:
        Nothing; logs a warning and optionally mutates
        ``failed_matches``.

    Raises:
        Nothing.
    """
    logger.warning("match %s failed: %s; skipping", url, exc)
    if failed_matches is not None:
        failed_matches.append(url)


def get_matches_from_event(
    event_url: str,
    use_cache: bool = True,
    robots_parser: RobotFileParser | None = None,
    robots_skipped: list[str] | None = None,
    failed_matches: list[str] | None = None,
    *,
    db_path: str | Path | None = None,
    delay_seconds: float | None = None,
    refresh_listing: bool = True,
) -> list[Match]:
    """Fetch (or load from cache) every match listed on an event page.

    Re-fetches the event page on every cached call, extracts its
    match links (:func:`parse_event_match_links`), then fetches/parses
    each match in page order (:func:`get_match`). The event listing is
    always re-fetched (and re-cached) because it changes as matches
    complete; completed match pages are immutable and still served
    from cache. A small delay
    (``POLITE_DELAY_SECONDS``) is inserted between consecutive
    *uncached* match fetch attempts to be polite to vlr.gg; cached
    matches incur no delay. Two per-match gates sit between the event
    page and each match fetch:

    - The cache is checked first: a match already cached is served
      with no HTTP request at all, and so is *not* subject to the
      robots gate — robots.txt governs fetching, not returning data we
      already have. The robots gate applies only to the path that
      would actually issue a new HTTP request: when ``robots_parser``
      is given, an uncached match URL is checked with
      :func:`assert_allowed` first and a disallowed match is logged
      and skipped (and, when ``robots_skipped`` is given, its URL is
      appended there so the caller's summary/exit code can surface the
      policy stop). (The CLI driver checks the event URL up front, but
      that only covers the listing page; without this per-match gate
      the majority of the requests this function makes would go out
      with zero permission check.)
    - A match that fails to fetch or parse (``VlrFetchError`` /
      ``VlrParseError`` / ``IllegalScoreError``) is logged and skipped
      rather than aborting the whole event, so matches already parsed
      and durably cached before the failure still count in the caller's
      run summary. The cached fast path is covered by the same
      isolation: a cached row that deserializes to an illegal final map
      score (``IllegalScoreError`` raised by
      :func:`cache.get_cached_match`) is logged and skipped too, not
      propagated to the caller. The skipped URL is also appended to
      ``failed_matches`` (when given), mirroring ``robots_skipped``, so
      the caller can surface per-match fetch/parse failures in its
      summary and exit code — otherwise an event whose matches all fail
      returns an empty list with no exception and would be miscounted
      as fully ok.

    Args:
        event_url: The vlr.gg event matches page URL.
        use_cache: When ``True`` (the default), read from and write to
            the page and match caches for every individual match, and
            re-fetch the event listing page fresh on every call
            (writing the new listing back to the cache). The listing
            is always re-fetched because it changes as matches
            complete, whereas completed match pages are immutable and
            safe to serve from cache. When ``False``, always fetch
            fresh and never touch either cache (and every match fetch
            is treated as uncached, so the polite delay applies
            between all of them).
        robots_parser: An already-parsed :class:`RobotFileParser`
            (normally the one ``scrape.main`` fetched once up front)
            to gate every uncached match URL with before fetching it.
            ``None`` (the default) performs no per-match robots check,
            keeping the function's existing behavior for callers that
            do not run under the robots gate.
        robots_skipped: An optional list the URLs of robots-disallowed
            matches are appended to (in page order), so the caller can
            fold the per-match policy skips into its summary and exit
            code — without this, a run whose event pages pass the gate
            but whose match pages are all disallowed would exit 0 and
            report success with zero data. ``None`` (the default) does
            not collect the skipped URLs; the skip is still logged as a
            warning either way.
        failed_matches: An optional list the URLs of matches that
            failed to fetch or parse are appended to (in page order),
            mirroring ``robots_skipped`` so the caller can fold
            per-match fetch/parse failures into its summary and exit
            code — without this, an event whose matches all fail
            (``VlrFetchError`` / ``VlrParseError`` /
            ``IllegalScoreError``) returns an empty list with no
            exception and would be miscounted as fully ok by a caller
            that only sees the empty result. ``None`` (the default)
            does not collect the failed URLs; the skip is still logged
            as a warning either way.
        db_path: Optional SQLite cache database path, keyword-only,
            forwarded to every page/match cache accessor and to
            :func:`get_match`. ``None`` (the default) uses the cache
            module's default path and omits the ``db_path`` keyword
            from those calls entirely.
        delay_seconds: Optional polite delay in seconds between
            consecutive uncached match fetches, keyword-only. ``None``
            (the default) uses :data:`POLITE_DELAY_SECONDS`; the
            scrape driver passes ``--delay`` here so a scope scrape can
            be more polite without changing the default daily run.
        refresh_listing: When ``True`` (the default), the event listing
            page is force-refreshed over HTTP on every cached call.
            When ``False`` and ``use_cache`` is ``True``, the listing
            is served from the page cache when present and fetched
            only on a cache miss (``force_refresh=False``). Has no
            effect when ``use_cache`` is ``False`` (always fetches).

    Returns:
        A list of parsed :class:`scraper.models.Match` objects, one
        per match link found on the event page that was not skipped,
        in page order. Matches skipped by the robots gate or by a
        per-match fetch/parse failure are not included (each skip is
        logged as a warning; robots skips are appended to
        ``robots_skipped`` and fetch/parse failures to
        ``failed_matches`` when those lists are given).

    Raises:
        VlrFetchError: If fetching the *event page* over HTTP fails.
            Per-match fetch failures no longer raise here: they are
            logged and the match is skipped.
        VlrBlockedError: If vlr.gg returns HTTP 403 or 429 on the
            event page or on any match page, or if
            :data:`MAX_CONSECUTIVE_5XX` consecutive HTTP 5xx responses
            have been seen. This is deliberately not recoverable: it
            propagates out so the scrape stops immediately instead of
            sending more requests.
        VlrParseError: If the event page is missing expected structure.
            Unrecognized veto-note phrasing does not raise —
            ``parse_match`` catches it, logs a warning, and leaves that
            match's ``veto_actions`` empty — so a single match's veto
            note can never discard the other matches already parsed
            from the event.
        IllegalScoreError: No longer raised from a per-match failure on
            either the uncached path or the cached fast path — a
            cached row deserializing to an illegal final map score
            (raised by :func:`cache.get_cached_match`) is caught,
            logged, and skipped like the other two per-match failures.
            It can still escape :func:`get_match` when that function is
            called directly.
    """
    db = _db_kwargs(db_path)
    delay = POLITE_DELAY_SECONDS if delay_seconds is None else delay_seconds
    # D1: the event listing page changes as matches complete, so it is
    # re-fetched on every cached call (and written back to the cache);
    # only immutable completed match pages keep the cached fast path.
    html = fetch_page(
        event_url,
        use_cache=use_cache,
        force_refresh=use_cache and refresh_listing,
        **db,
    )
    links = parse_event_match_links(html)
    matches: list[Match] = []
    fetched = False
    for link in links:
        url = link if link.startswith("http") else BASE_URL + link
        # Cached fast path first: serving an already-cached row makes no
        # HTTP request, so it is not subject to the robots gate —
        # robots.txt governs *fetching*, not returning data we already
        # have. (Gating before the cache check would let a later-
        # tightened robots.txt silently drop already-cached results with
        # no corresponding reduction in site load.) A corrupt cached row
        # deserializing to an illegal score is still isolated like any
        # other per-match failure.
        if use_cache:
            try:
                cached = get_cached_match(extract_match_id(url), **db)
            except RECOVERABLE_EXCEPTIONS as exc:
                _record_match_skip(url, exc, failed_matches)
                continue
            if cached is not None:
                # The row is already in hand: append it directly rather
                # than re-deriving the match ID and re-querying the
                # cache through get_match, which would double cache I/O
                # on the common idempotent-rerun path.
                matches.append(cached)
                continue
        # Robots gate: applies only to the fetch path below — the one
        # that would actually issue a new HTTP request.
        if robots_parser is not None:
            try:
                assert_allowed(url, robots_parser)
            except VlrRobotsError as exc:
                logger.warning(
                    "robots.txt disallows match %s: %s; skipping", url, exc
                )
                if robots_skipped is not None:
                    robots_skipped.append(url)
                continue
        try:
            if fetched:
                time.sleep(delay)
            fetched = True
            matches.append(get_match(url, use_cache=use_cache, **db))
        except RECOVERABLE_EXCEPTIONS as exc:
            # One bad match must not discard the matches already
            # parsed/cached for this event: log and move on, so a
            # partial run's summary still counts what succeeded.
            _record_match_skip(url, exc, failed_matches)
    return matches
