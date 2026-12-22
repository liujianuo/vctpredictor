"""M55a pre-debut roster identity continuity driver.

Applies the standing three-player identity rule *before* a team plays
its first match of a season, using the current vlr.gg team-page roster
(``.team-roster-item`` entries with no role tag are starters). The
driver reads the upcoming fixtures' team ids, politely fetches each
team page through the scope's SQLite page cache, and compares the
starters with every identity's last complete roster in the dataset.

Rules (M55a D2-D9):

- D2 decisions per fixture page: ``no_evidence`` (fetch/parse failed or
  zero starters), ``keep`` (own overlap >= 3), ``inconclusive`` (own
  identity has no complete last roster, or the maximum possible overlap
  cannot reach 3), ``continue`` (a candidate identity shares >= 3
  starters; most recent wins, a recency tie is ``ambiguous``), ``new``
  (no candidate and own maximum possible overlap < 3, key
  ``"<page>@predebut"``), and ``debut`` (no candidate, no history). A
  uniqueness pass demotes any ``continue`` page that shares its
  effective key with another fixture page to ``conflict``.
- D3 ``--no-split`` turns the ``new`` decision into ``inconclusive``.
- D4 manual overrides in the repo-root overrides file (``continue``,
  ``new``, ``ignore``) beat roster evidence; an unresolved ``continue``
  source yields ``override_unresolved``. A structurally invalid file
  exits 2.
- D5 overrides are opt-in and consumed only by the live export and
  data backing via :func:`drivers.identity_keys.feature_key_for_page`.
- D6 each artifact entry records ``page_last_side`` so consumers can
  drop stale or dangling overrides.
- D7 the artifact is ``<output-dir>/<version>/pre_debut_identities.json``
  (gitignored), written atomically after deleting any previous copy.
- D8 politeness: robots.txt is fetched once per run only if a page
  needs HTTP, every URL is robots-checked, ``--delay`` (minimum
  :data:`scraper.vlr.POLITE_DELAY_SECONDS`) is slept before every HTTP
  request except the first, at most ``--max-fetches`` page fetches are
  made, and a :class:`scraper.vlr.VlrBlockedError` stops immediately.
- D9 page ids come from the upcoming fixtures file in first-seen order.

Exit codes: ``0`` on success (including per-team failures, a robots
failure, offline runs and an empty/missing fixtures file), ``2`` on a
usage/config error (invalid overrides, unknown scope without
``--cache-db``, unreadable dataset tables), and ``5`` when vlr.gg
blocked or rate-limited a request (the artifact is written with the
progress so far; never retry automatically).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.robotparser import RobotFileParser

import pandas as pd

from drivers import (
    evaluate,
    identity_keys,
    resolve_identities,
    scrape_fixtures,
)
from scraper import cache as scraper_cache
from scraper import teams as scraper_teams
from scraper import vlr
from utils import asof
from utils import config as config_module
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_FILENAME = "pre_debut_identities.json"
SCHEMA_VERSION = 1
DEFAULT_OVERRIDES = REPO_ROOT / "pre_debut_identity_overrides.json"
DEFAULT_TTL_HOURS = 48.0
DEFAULT_MAX_FETCHES = 64
MIN_RETAINED = 3

_DECISION_ORDER = (
    "keep",
    "continue",
    "new",
    "inconclusive",
    "no_evidence",
    "debut",
    "ambiguous",
    "conflict",
    "override_unresolved",
)


class PreDebutOverridesError(ValueError):
    """The pre-debut overrides file is structurally invalid (exit 2)."""


def _utc_now() -> datetime:
    """Return the current naive UTC datetime with second precision.

    Returns:
        ``datetime.now`` in UTC with ``tzinfo`` stripped and microseconds
        zeroed, matching the artifact timestamp format.

    Raises:
        Nothing.
    """
    return datetime.now(timezone.utc).replace(  # noqa: UP017
        tzinfo=None, microsecond=0
    )


def _naive_utc(value: datetime) -> datetime:
    """Convert a datetime to naive UTC with second precision.

    Args:
        value: A naive or timezone-aware datetime.

    Returns:
        The equivalent naive UTC datetime with microseconds zeroed.

    Raises:
        Nothing.
    """
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(  # noqa: UP017
            tzinfo=None
        )
    return value.replace(microsecond=0)


def _format_timestamp(value: datetime) -> str:
    """Format a datetime as a naive-UTC second-precision ISO string.

    Args:
        value: The datetime to format.

    Returns:
        A ``YYYY-MM-DDTHH:MM:SS`` string.

    Raises:
        Nothing.
    """
    return _naive_utc(value).isoformat(timespec="seconds")


def _parse_now_arg(value: str) -> datetime:
    """Parse a ``--now`` ISO timestamp into a naive UTC datetime.

    Args:
        value: The raw command-line value, e.g. ``"2026-12-20T00:00:00"``
            or with a trailing ``Z``.

    Returns:
        The parsed naive UTC datetime with second precision.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a valid ISO-8601
            datetime.
    """
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --now value {value!r}: expected ISO datetime"
        ) from exc
    return _naive_utc(parsed)


def _non_negative_int(value: str) -> int:
    """Parse a non-negative integer command-line argument.

    Args:
        value: The raw command-line value.

    Returns:
        The parsed integer, which is >= 0.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not an integer or is
            negative.
    """
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected an integer, got {value!r}"
        ) from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"value must be >= 0, got {parsed}"
        )
    return parsed


def _non_negative_float(value: str) -> float:
    """Parse a non-negative float command-line argument.

    Args:
        value: The raw command-line value.

    Returns:
        The parsed float, which is >= 0.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a finite float or
            is negative.
    """
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a number, got {value!r}"
        ) from exc
    if parsed < 0 or math.isnan(parsed) or math.isinf(parsed):
        raise argparse.ArgumentTypeError(
            f"value must be a finite number >= 0, got {value!r}"
        )
    return parsed


def load_pre_debut_overrides(
    path: str | Path,
) -> dict[str, dict[str, Any]]:
    """Load and structurally validate the pre-debut overrides file (D4).

    The file is ``{"schema_version": 1, "overrides": [...]}``. Each
    entry has a digit-only unique string ``page_id``, an ``action`` in
    ``{"continue", "new", "ignore"}`` and a non-empty string ``reason``;
    ``continue`` additionally needs a digit-only ``from_page_id``. A
    missing file yields an empty mapping (no overrides).

    Args:
        path: The overrides file path.

    Returns:
        A dict keyed by ``page_id`` mapping to the raw entry dict.

    Raises:
        PreDebutOverridesError: On any structural violation (wrong
            schema version, non-list overrides, non-digit or duplicate
            page ids, unknown action, missing/blank reason, or a
            ``continue`` missing ``from_page_id``).
        OSError: If the file exists but cannot be read.
        ValueError: If the file is not valid JSON.
    """
    file_path = Path(path)
    if not file_path.exists():
        logger.info(
            "pre-debut overrides file %s not found; no overrides loaded",
            file_path,
        )
        return {}
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise PreDebutOverridesError(
            "overrides schema_version must be 1"
        )
    entries = raw.get("overrides")
    if not isinstance(entries, list):
        raise PreDebutOverridesError("overrides must be a list")

    out: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise PreDebutOverridesError(
                f"overrides[{index}] must be an object"
            )
        page_id = entry.get("page_id")
        if (
            not isinstance(page_id, str)
            or not page_id
            or not page_id.isdigit()
            or not page_id.isascii()
        ):
            raise PreDebutOverridesError(
                f"overrides[{index}] page_id must be digits"
            )
        if page_id in out:
            raise PreDebutOverridesError(
                f"overrides[{index}] duplicates page_id {page_id}"
            )
        action = entry.get("action")
        if action not in ("continue", "new", "ignore"):
            raise PreDebutOverridesError(
                f"overrides[{index}] unknown action {action!r}"
            )
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise PreDebutOverridesError(
                f"overrides[{index}] reason missing"
            )
        if action == "continue":
            from_page = entry.get("from_page_id")
            if (
                not isinstance(from_page, str)
                or not from_page
                or not from_page.isdigit()
                or not from_page.isascii()
            ):
                raise PreDebutOverridesError(
                    f"overrides[{index}] continue needs from_page_id"
                )
        out[page_id] = entry
    return out


def identity_last_rosters(
    matches_df: pd.DataFrame,
    pms_df: pd.DataFrame,
    identities_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Return each identity's latest complete five-player roster (D2).

    Calls :func:`drivers.resolve_identities.build_side_rosters` and
    joins each identity row to its side's roster, keeping the side with
    the latest ``(date, match_id)`` that has a complete five-id roster.
    Every identity in ``identities_df`` appears in the result; an
    identity with no complete roster has ``roster`` ``None``.

    Args:
        matches_df: The raw matches table (needs ``match_id``/``date``
            and the side team columns).
        pms_df: The player_map_stats table (as expected by
            :func:`drivers.resolve_identities.build_side_rosters`).
        identities_df: The team_identities table.

    Returns:
        A dict mapping ``team_identity_id`` to a dict with keys
        ``roster`` (``frozenset[str] | None``), ``date``
        (``pd.Timestamp | None``), ``match_id``, ``team_id`` and
        ``team_name`` (all ``str | None`` when no complete roster).

    Raises:
        KeyError: If a required matches/identities column is absent.
        ValueError: If a match date is null or unparseable (from
            ``utils.asof.parse_date_column``).
    """
    asof.require_columns(
        matches_df,
        ("match_id", "date", "team1_id", "team2_id"),
        "matches",
    )
    dates = asof.parse_date_column(matches_df["date"])
    match_dates: dict[str, pd.Timestamp] = {}
    for position, (_, row) in enumerate(matches_df.iterrows()):
        match_dates[str(row["match_id"])] = dates.iloc[position]

    sides = resolve_identities.build_side_rosters(matches_df, pms_df)
    side_by_key = {
        (str(side["match_id"]), int(side["side"])): side
        for side in sides
    }
    out: dict[str, dict[str, Any]] = {}
    best_key: dict[str, tuple[pd.Timestamp, str]] = {}
    for _, row in identities_df.iterrows():
        identity_id = str(row["team_identity_id"])
        out.setdefault(
            identity_id,
            {
                "roster": None,
                "date": None,
                "match_id": None,
                "team_id": None,
                "team_name": None,
            },
        )
        key = (str(row["match_id"]), int(row["side"]))
        side = side_by_key.get(key)
        if side is None or side["roster"] is None:
            continue
        match_ts = match_dates.get(str(row["match_id"]))
        if match_ts is None:
            continue
        recency = (match_ts, str(row["match_id"]))
        previous = best_key.get(identity_id)
        if previous is not None and recency <= previous:
            continue
        best_key[identity_id] = recency
        team_id = side["team_id"]
        out[identity_id] = {
            "roster": side["roster"],
            "date": match_ts,
            "match_id": str(row["match_id"]),
            "team_id": (
                None if team_id is None or pd.isna(team_id)
                else str(team_id)
            ),
            "team_name": side["team_name"],
        }
    return out


def page_latest_sides(
    matches_df: pd.DataFrame,
    identities_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Return each page's latest match side and identity (D2).

    Iterates the identity table joined to the matches dates and keeps,
    for each raw page id (``team_id``), the side with the latest
    ``(date, match_id, side)``. The returned dict drives "page has
    history", ``own`` and the artifact's ``page_last_side`` / 
    ``page_identity`` fields.

    Args:
        matches_df: The raw matches table (needs ``match_id``/``date``
            and the side team id columns).
        identities_df: The team_identities table (needs ``match_id``,
            ``side``, ``team_id`` and ``team_identity_id``).

    Returns:
        A dict mapping page id to a dict with keys ``identity``,
        ``date`` (``pd.Timestamp``), ``match_id`` and ``team_name``.
        Pages appearing only in identities without a matching match
        row are omitted.

    Raises:
        KeyError: If a required column is absent.
        ValueError: If a match date is null or unparseable (from
            ``utils.asof.parse_date_column``).
    """
    asof.require_columns(
        matches_df,
        ("match_id", "date", "team1_id", "team2_id"),
        "matches",
    )
    dates = asof.parse_date_column(matches_df["date"])
    match_dates: dict[str, pd.Timestamp] = {}
    for position, (_, row) in enumerate(matches_df.iterrows()):
        match_dates[str(row["match_id"])] = dates.iloc[position]

    ident_by_key: dict[tuple[str, int], tuple[str, str | None]] = {}
    for _, row in identities_df.iterrows():
        key = (str(row["match_id"]), int(row["side"]))
        team_id = row["team_id"]
        page = (
            None if team_id is None or pd.isna(team_id)
            else str(team_id)
        )
        ident_by_key[key] = (str(row["team_identity_id"]), page)

    # Latest side per page, ordered by (date, match_id, side).
    best: dict[str, tuple[tuple[pd.Timestamp, str, int], dict]] = {}
    for _, row in matches_df.iterrows():
        match_id = str(row["match_id"])
        match_ts = match_dates.get(match_id)
        if match_ts is None:
            continue
        for side_num, team_key in ((1, "team1"), (2, "team2")):
            raw_page = row[f"{team_key}_id"]
            if raw_page is None or pd.isna(raw_page):
                continue
            page = str(raw_page)
            ident = ident_by_key.get((match_id, side_num))
            identity_id = ident[0] if ident is not None else None
            team_name = row.get(f"{team_key}_name")
            recency = (match_ts, match_id, side_num)
            previous = best.get(page)
            if previous is not None and recency <= previous[0]:
                continue
            best[page] = (
                recency,
                {
                    "identity": identity_id,
                    "date": match_ts,
                    "match_id": match_id,
                    "team_name": (
                        None if team_name is None
                        or (isinstance(team_name, float)
                            and pd.isna(team_name))
                        else str(team_name)
                    ),
                },
            )
    return {page: item[1] for page, item in best.items()}


def _make_entry(
    page_id: str,
    *,
    team_name: str | None,
    decision: str,
    key: str | None = None,
    matched_identity: str | None = None,
    matched_page: str | None = None,
    matched_team_name: str | None = None,
    retained: int | None = None,
    page_identity: str | None = None,
    page_last_side: str | None = None,
    roster: Sequence[str] | None = None,
    roster_fetched_at: str | None = None,
    source: str = "roster",
    detail: str | None = None,
) -> dict[str, Any]:
    """Build one D7 artifact entry dict.

    Args:
        page_id: The numeric vlr.gg page id string.
        team_name: The team display name (fixture-scraped or parsed).
        decision: The decision string.
        key: The override feature key (non-null only for continue/new).
        matched_identity: The matched identity id, if any.
        matched_page: The matched identity's page id, if any.
        matched_team_name: The matched identity's display name, if any.
        retained: The count of retained starters, if known.
        page_identity: The page's own latest identity id, if any.
        page_last_side: The page's latest side ISO timestamp, if any.
        roster: The parsed starter ids, in page order.
        roster_fetched_at: The roster page's cache timestamp, if any.
        source: ``"roster"`` or ``"override"``.
        detail: Optional human-readable detail string.

    Returns:
        The artifact entry dict with the exact D7 fields.

    Raises:
        Nothing.
    """
    roster_list = list(roster or [])
    return {
        "page_id": page_id,
        "team_name": team_name,
        "decision": decision,
        "key": key,
        "matched_identity": matched_identity,
        "matched_page": matched_page,
        "matched_team_name": matched_team_name,
        "retained": retained,
        "page_identity": page_identity,
        "page_last_side": page_last_side,
        "roster": roster_list,
        "roster_size": len(roster_list),
        "roster_fetched_at": roster_fetched_at,
        "source": source,
        "detail": detail,
    }


def decide_pre_debut(
    page_ids: Sequence[str],
    team_names: Mapping[str, str | None],
    rosters: Mapping[str, Sequence[str] | None],
    roster_fetched_at: Mapping[str, str | None],
    identity_rosters: Mapping[str, Mapping[str, Any]],
    page_sides: Mapping[str, Mapping[str, Any]],
    keys_by_identity: Mapping[str, str],
    lookup: Mapping[str, list[tuple[pd.Timestamp, str, str]]],
    as_of_date: str,
    overrides: Mapping[str, Mapping[str, Any]],
    *,
    split_enabled: bool = True,
) -> list[dict[str, Any]]:
    """Apply the M55a D2-D4 decision engine plus D2's uniqueness pass.

    Pure: it reads only its arguments and logs WARNING lines for
    uniqueness demotions, unresolved overrides and ambiguous recency
    ties. Every page in ``page_ids`` yields exactly one D7 entry, sorted
    by ``page_id``.

    Args:
        page_ids: The fixture page ids in first-seen order.
        team_names: Page id -> display name (fixture-scraped or parsed).
        rosters: Page id -> parsed starter ids, or ``None`` when the
            fetch/parse failed.
        roster_fetched_at: Page id -> roster cache timestamp or ``None``.
        identity_rosters: The result of :func:`identity_last_rosters`.
        page_sides: The result of :func:`page_latest_sides`.
        keys_by_identity: Identity id -> feature key (from
            :func:`drivers.identity_keys.identity_feature_keys`).
        lookup: The page-key lookup from
            :func:`drivers.identity_keys.build_page_key_lookup`.
        as_of_date: The as-of ISO timestamp for the default effective
            key calculation (the artifact's ``computed_at``).
        overrides: Validated override entries keyed by page id.
        split_enabled: When ``False`` (``--no-split``), rule 5's
            ``new`` becomes ``inconclusive``.

    Returns:
        The sorted list of artifact entry dicts (all D7 fields).

    Raises:
        ValueError: If ``as_of_date`` is unparseable (propagated from
            :func:`drivers.identity_keys.feature_key_for_page` during
            the uniqueness pass).
    """
    entries: list[dict[str, Any]] = []
    for page in page_ids:
        roster_raw = rosters.get(page)
        roster = (
            list(dict.fromkeys(str(p) for p in roster_raw))
            if roster_raw is not None
            else []
        )
        fetched_at = roster_fetched_at.get(page)
        team_name = team_names.get(page)
        side = page_sides.get(str(page))
        own = side.get("identity") if side is not None else None
        has_history = side is not None and own is not None
        page_last_side = (
            side["date"].isoformat()
            if side is not None and side.get("date") is not None
            else None
        )
        common = {
            "team_name": team_name,
            "page_identity": own,
            "page_last_side": page_last_side,
            "roster": roster,
            "roster_fetched_at": fetched_at,
        }
        override = overrides.get(str(page))
        if override is not None:
            action = override["action"]
            reason = str(override["reason"]).strip()
            if action == "ignore":
                decision = "keep" if has_history else "debut"
                entries.append(
                    _make_entry(
                        str(page),
                        decision=decision,
                        source="override",
                        detail=f"override ignore: {reason}",
                        **common,
                    )
                )
                continue
            if action == "new":
                if has_history:
                    entries.append(
                        _make_entry(
                            str(page),
                            decision="new",
                            key=f"{page}@predebut",
                            source="override",
                            detail=f"override new: {reason}",
                            **common,
                        )
                    )
                else:
                    entries.append(
                        _make_entry(
                            str(page),
                            decision="debut",
                            source="override",
                            detail=f"override new (no history): {reason}",
                            **common,
                        )
                    )
                continue
            # action == "continue"
            from_page = str(override["from_page_id"])
            from_side = page_sides.get(from_page)
            from_identity = (
                from_side.get("identity")
                if from_side is not None
                else None
            )
            key = (
                keys_by_identity.get(from_identity)
                if from_identity is not None
                else None
            )
            if from_side is None or from_identity is None or key is None:
                logger.warning(
                    "pre-debut override for page %s unresolved: source "
                    "page %s has no history",
                    page,
                    from_page,
                )
                entries.append(
                    _make_entry(
                        str(page),
                        decision="override_unresolved",
                        source="override",
                        detail=(
                            f"override continue source page {from_page} "
                            f"has no history: {reason}"
                        ),
                        **common,
                    )
                )
                continue
            retained = None
            from_info = identity_rosters.get(from_identity)
            if roster and from_info is not None:
                from_roster = from_info.get("roster")
                if from_roster is not None:
                    retained = len(set(roster) & from_roster)
            entries.append(
                _make_entry(
                    str(page),
                    decision="continue",
                    key=key,
                    matched_identity=from_identity,
                    matched_page=from_page,
                    matched_team_name=from_side.get("team_name"),
                    retained=retained,
                    source="override",
                    detail=f"override continue: {reason}",
                    **common,
                )
            )
            continue

        if roster_raw is None or len(roster) == 0:
            detail = (
                "roster fetch/parse failed"
                if roster_raw is None
                else "no starters on team page"
            )
            entries.append(
                _make_entry(
                    str(page),
                    decision="no_evidence",
                    detail=detail,
                    **common,
                )
            )
            continue

        starters = set(roster)
        n_starters = len(roster)

        if has_history:
            own_info = identity_rosters.get(own) or {}
            own_roster = own_info.get("roster")
            if own_roster is None:
                entries.append(
                    _make_entry(
                        str(page),
                        decision="inconclusive",
                        detail="own identity has no complete last roster",
                        **common,
                    )
                )
                continue
            ov_own = len(starters & own_roster)
            if ov_own >= MIN_RETAINED:
                entries.append(
                    _make_entry(
                        str(page),
                        decision="keep",
                        retained=ov_own,
                        **common,
                    )
                )
                continue
        else:
            ov_own = None

        candidates: list[tuple[str, Mapping[str, Any], int]] = []
        for identity_id, info in identity_rosters.items():
            if identity_id == own:
                continue
            other_roster = info.get("roster")
            if other_roster is None:
                continue
            overlap = len(starters & other_roster)
            if overlap >= MIN_RETAINED:
                candidates.append((identity_id, info, overlap))

        if candidates:
            recencies = {
                identity_id: (info.get("date"), info.get("match_id"))
                for identity_id, info, _overlap in candidates
            }
            best_recency = max(recencies.values())
            winners = [
                item
                for item in candidates
                if recencies[item[0]] == best_recency
            ]
            if len(winners) > 1:
                names = ", ".join(
                    f"{iid}:{overlap}"
                    for iid, _info, overlap in sorted(
                        winners, key=lambda item: item[0]
                    )
                )
                logger.warning(
                    "pre-debut page %s ambiguous: recency tie among %s",
                    page,
                    names,
                )
                entries.append(
                    _make_entry(
                        str(page),
                        decision="ambiguous",
                        detail=f"recency tie among {names}",
                        **common,
                    )
                )
                continue
            identity_id, info, overlap = winners[0]
            key = keys_by_identity.get(identity_id)
            if key is None:
                entries.append(
                    _make_entry(
                        str(page),
                        decision="inconclusive",
                        detail="matched identity has no feature key",
                        **common,
                    )
                )
                continue
            entries.append(
                _make_entry(
                    str(page),
                    decision="continue",
                    key=key,
                    matched_identity=identity_id,
                    matched_page=info.get("team_id"),
                    matched_team_name=info.get("team_name"),
                    retained=overlap,
                    **common,
                )
            )
            continue

        if not has_history:
            entries.append(
                _make_entry(str(page), decision="debut", **common)
            )
            continue

        assert ov_own is not None
        max_possible = ov_own + max(0, 5 - n_starters)
        if max_possible < MIN_RETAINED:
            if split_enabled:
                entries.append(
                    _make_entry(
                        str(page),
                        decision="new",
                        key=f"{page}@predebut",
                        retained=ov_own,
                        **common,
                    )
                )
            else:
                entries.append(
                    _make_entry(
                        str(page),
                        decision="inconclusive",
                        retained=ov_own,
                        detail=(
                            "split disabled (--no-split); maximum "
                            f"possible overlap {max_possible} < "
                            f"{MIN_RETAINED}"
                        ),
                        **common,
                    )
                )
        else:
            entries.append(
                _make_entry(
                    str(page),
                    decision="inconclusive",
                    retained=ov_own,
                    detail=(
                        f"maximum possible overlap {max_possible} >= "
                        f"{MIN_RETAINED} with {n_starters} starters"
                    ),
                    **common,
                )
            )

    # D2 uniqueness pass: no two fixture pages may share an effective
    # key. Every continue page in a colliding group is demoted to
    # conflict (key null); repeat because the demoted page's effective
    # key falls back to its default key.
    while True:
        groups: dict[str, list[dict[str, Any]]] = {}
        for entry in entries:
            if (
                entry["decision"] in ("continue", "new")
                and entry["key"] is not None
            ):
                effective = entry["key"]
            else:
                effective = identity_keys.feature_key_for_page(
                    entry["page_id"], as_of_date, lookup
                )
            groups.setdefault(effective, []).append(entry)
        demotions = []
        for effective, group in groups.items():
            pages = {entry["page_id"] for entry in group}
            if len(pages) <= 1:
                continue
            for entry in group:
                if entry["decision"] == "continue":
                    demotions.append((entry, effective, sorted(pages)))
        if not demotions:
            break
        for entry, effective, pages in demotions:
            logger.warning(
                "pre-debut page %s demoted to conflict: effective key "
                "%s is shared with pages %s",
                entry["page_id"],
                effective,
                pages,
            )
            entry["decision"] = "conflict"
            entry["key"] = None
            entry["detail"] = (
                f"effective key {effective} shared with pages {pages}"
            )

    entries.sort(key=lambda entry: str(entry["page_id"]))
    return entries


def fetch_rosters(
    page_ids: Sequence[str],
    *,
    cache_db: Path,
    ttl_hours: float,
    max_fetches: int,
    delay: float,
    offline: bool,
    fetch_page: Callable[[str], str],
    robots: Callable[[], RobotFileParser],
    sleep: Callable[[float], None],
    now: Callable[[], datetime],
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Fetch and parse team-page rosters politely (D8).

    implements the cache/TTL/robots/delay/cap/offline rules: fresh
    cached pages make no HTTP request; stale or missing pages are
    refetched (robots checked once lazily, sleep before every HTTP
    request except the first, at most ``max_fetches`` page requests),
    pages over the cap use a stale cached copy if present else
    ``no_evidence``, a blocked response stops all further requests, and
    a robots fetch failure falls back to cached pages only.

    Args:
        page_ids: The unique page ids in fixture first-seen order.
        cache_db: The scope's SQLite cache database path.
        ttl_hours: Cache TTL in hours (``is_stale`` against it).
        max_fetches: Maximum team-page HTTP fetches this run.
        delay: Seconds between HTTP requests; clamped to at least
            :data:`scraper.vlr.POLITE_DELAY_SECONDS`.
        offline: When ``True`` make zero HTTP requests.
        fetch_page: Injectable team-page fetcher (``url -> html``).
        robots: Injectable robots.txt parser fetcher.
        sleep: Injectable sleep callable (``seconds -> None``).
        now: Injectable clock for the fetched-at fallback when a fake
            fetch does not write the cache.

    Returns:
        A ``(evidence, blocked)`` tuple: ``evidence`` maps page id to
        ``{"roster", "roster_fetched_at", "team_name"}`` (roster
        ``None`` when no page HTML was available; an empty list when
        the page had no starters), and ``blocked`` is ``True`` iff a
        :class:`scraper.vlr.VlrBlockedError` occurred.

    Raises:
        Nothing for per-team fetch/parse failures, a robots failure or
        a block (all logged); sqlite errors from the cache propagate.
    """
    evidence: dict[str, dict[str, Any]] = {
        str(page): {
            "roster": None,
            "roster_fetched_at": None,
            "team_name": None,
        }
        for page in page_ids
    }
    if not page_ids:
        return evidence, False

    delay_value = float(delay)
    if delay_value < vlr.POLITE_DELAY_SECONDS:
        logger.warning(
            "pre-debut delay %.3f below polite minimum %.1f; using "
            "the minimum",
            delay_value,
            vlr.POLITE_DELAY_SECONDS,
        )
        delay_value = vlr.POLITE_DELAY_SECONDS
    ttl_seconds = int(ttl_hours * 3600)

    cached: dict[str, tuple[str, str] | None] = {}
    for page in page_ids:
        url = scraper_teams.team_page_url(str(page))
        cached[str(page)] = scraper_cache.get_cached_page_with_time(
            url, db_path=cache_db
        )

    robots_parser: RobotFileParser | None = None
    robots_attempted = False
    robots_unavailable = False
    blocked = False
    http_requests = 0
    page_fetches = 0

    for page in page_ids:
        page = str(page)
        if blocked:
            continue
        url = scraper_teams.team_page_url(page)
        cache_entry = cached.get(page)
        html: str | None = None
        fetched_at: str | None = None

        if offline:
            if cache_entry is not None:
                html, fetched_at = cache_entry
            else:
                logger.warning(
                    "pre-debut page %s not cached and --offline; "
                    "no evidence",
                    page,
                )
        elif cache_entry is not None and not scraper_cache.is_stale(
            cache_entry[1], ttl_seconds
        ):
            html, fetched_at = cache_entry
        else:
            if robots_unavailable:
                if cache_entry is not None:
                    html, fetched_at = cache_entry
                else:
                    logger.warning(
                        "pre-debut page %s not cached and robots.txt "
                        "unavailable; no evidence",
                        page,
                    )
            elif page_fetches >= max_fetches:
                if cache_entry is not None:
                    logger.info(
                        "pre-debut page %s over --max-fetches; using "
                        "stale cached copy",
                        page,
                    )
                    html, fetched_at = cache_entry
                else:
                    logger.warning(
                        "pre-debut page %s over --max-fetches and not "
                        "cached; no evidence",
                        page,
                    )
            else:
                if not robots_attempted:
                    robots_attempted = True
                    if http_requests:
                        sleep(delay_value)
                    http_requests += 1
                    try:
                        robots_parser = robots()
                    except vlr.VlrBlockedError as exc:
                        logger.error(
                            "stopping immediately: vlr.gg blocked or "
                            "rate-limited the robots.txt fetch (%s); "
                            "do not retry",
                            exc,
                        )
                        blocked = True
                        continue
                    except (vlr.VlrFetchError, OSError) as exc:
                        logger.warning(
                            "could not fetch robots.txt (%s); using "
                            "cached pages only",
                            exc,
                        )
                        robots_unavailable = True
                if blocked:
                    continue
                if robots_unavailable:
                    if cache_entry is not None:
                        html, fetched_at = cache_entry
                    else:
                        logger.warning(
                            "pre-debut page %s not cached and "
                            "robots.txt unavailable; no evidence",
                            page,
                        )
                else:
                    allowed = True
                    try:
                        vlr.assert_allowed(url, robots_parser)
                    except vlr.VlrRobotsError as exc:
                        logger.warning(
                            "pre-debut page %s disallowed by "
                            "robots.txt (%s); no evidence",
                            page,
                            exc,
                        )
                        allowed = False
                    if not allowed:
                        if cache_entry is not None:
                            html, fetched_at = cache_entry
                        else:
                            continue
                    else:
                        if http_requests:
                            sleep(delay_value)
                        http_requests += 1
                        page_fetches += 1
                        try:
                            html = fetch_page(url)
                        except vlr.VlrBlockedError as exc:
                            logger.error(
                                "stopping immediately: vlr.gg blocked "
                                "or rate-limited team page %s (%s); "
                                "do not retry",
                                page,
                                exc,
                            )
                            blocked = True
                            continue
                        except (
                            vlr.VlrFetchError,
                            vlr.VlrParseError,
                            OSError,
                        ) as exc:
                            logger.warning(
                                "pre-debut page %s fetch failed "
                                "(%s); no evidence",
                                page,
                                exc,
                            )
                            continue
                        try:
                            stored = (
                                scraper_cache.get_cached_page_with_time(
                                    url, db_path=cache_db
                                )
                            )
                        except Exception:  # noqa: BLE001 - best effort
                            stored = None
                        if stored is not None and stored[0] == html:
                            fetched_at = stored[1]
                        else:
                            fetched_at = _format_timestamp(now())

        if html is None:
            continue
        try:
            roster_entries = scraper_teams.parse_team_roster(html)
        except (vlr.VlrParseError, ValueError, TypeError) as exc:
            logger.warning(
                "pre-debut page %s roster parse failed (%s); no evidence",
                page,
                exc,
            )
            continue
        starters = scraper_teams.starter_ids(roster_entries)
        team_name = None
        try:
            team_name = scraper_teams.parse_team_page(html).name
        except vlr.VlrParseError:
            team_name = None
        evidence[page] = {
            "roster": starters,
            "roster_fetched_at": fetched_at,
            "team_name": team_name,
        }
    return evidence, blocked


def _read_fixture_teams(
    path: Path,
) -> tuple[list[str], dict[str, str | None]]:
    """Read fixture team ids and scraped names in first-seen order (D9).

    Digit-only ids are accepted and de-duplicated; a missing, empty or
    unreadable fixtures file yields no teams plus an INFO/WARNING log so
    the caller writes a zero-entry artifact and exits 0.

    Args:
        path: The upcoming fixtures JSON path.

    Returns:
        A ``(page_ids, names)`` tuple: page ids in first-seen order and
        a page id -> scraped display name mapping (``None`` when no
        non-blank scraped name was present).

    Raises:
        Nothing; missing/malformed fixture files are logged and yield
        empty results.
    """
    if not path.exists():
        logger.info(
            "pre-debut fixtures file %s not found; writing zero entries",
            path,
        )
        return [], {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning(
            "pre-debut fixtures file %s unreadable (%s); writing zero "
            "entries",
            path,
            exc,
        )
        return [], {}
    if not text.strip():
        logger.info(
            "pre-debut fixtures file %s is empty; writing zero entries",
            path,
        )
        return [], {}
    try:
        raw = json.loads(text)
    except ValueError as exc:
        logger.warning(
            "pre-debut fixtures file %s unreadable (%s); writing zero "
            "entries",
            path,
            exc,
        )
        return [], {}
    if not isinstance(raw, dict):
        logger.warning(
            "pre-debut fixtures file %s has no fixtures list; writing "
            "zero entries",
            path,
        )
        return [], {}
    fixtures = raw.get("fixtures")
    if not isinstance(fixtures, list):
        logger.warning(
            "pre-debut fixtures file %s has no fixtures list; writing "
            "zero entries",
            path,
        )
        return [], {}
    if not fixtures:
        logger.info(
            "pre-debut fixtures file %s is empty; writing zero entries",
            path,
        )
        return [], {}

    page_ids: list[str] = []
    names: dict[str, str | None] = {}
    for entry in fixtures:
        if not isinstance(entry, dict):
            continue
        for id_key, name_key in (
            ("team_a_id", "team_a_name"),
            ("team_b_id", "team_b_name"),
        ):
            raw_id = entry.get(id_key)
            if (
                not isinstance(raw_id, str)
                or not raw_id
                or not raw_id.isdigit()
                or not raw_id.isascii()
            ):
                continue
            if raw_id not in names:
                page_ids.append(raw_id)
                names[raw_id] = None
            raw_name = entry.get(name_key)
            if (
                names[raw_id] is None
                and isinstance(raw_name, str)
                and raw_name.strip()
            ):
                names[raw_id] = raw_name.strip()
    if not page_ids:
        logger.info(
            "pre-debut fixtures file %s has no digit team ids; writing "
            "zero entries",
            path,
        )
    return page_ids, names


def _write_artifact_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write an artifact JSON payload atomically via temp + replace.

    Creates the parent directory if needed, writes sorted, indented
    JSON with a trailing newline to a temporary file in the same
    directory, fsyncs it, and replaces ``path`` with
    :func:`os.replace`. Cleans up the temporary file on failure.

    Args:
        path: The destination artifact path.
        payload: The JSON-serializable artifact mapping.

    Returns:
        Nothing.

    Raises:
        OSError: If the directory cannot be created, the file cannot be
            written, or ``os.replace`` fails.
        TypeError: If ``payload`` is not JSON-serializable.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    tmp_path = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(
                json.dumps(payload, indent=2, sort_keys=True) + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass


def run_pre_debut(
    *,
    output_dir: Path | str,
    version: str = "v1",
    scope: str | None = None,
    cache_db: Path | str | None = None,
    fixtures_path: Path | str | None = None,
    overrides_path: Path | str | None = None,
    ttl_hours: float = DEFAULT_TTL_HOURS,
    max_fetches: int = DEFAULT_MAX_FETCHES,
    delay: float = vlr.POLITE_DELAY_SECONDS,
    offline: bool = False,
    split_enabled: bool = True,
    now: Callable[[], datetime] = _utc_now,
    fetch_page: Callable[[str], str] | None = None,
    robots: Callable[[], RobotFileParser] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Run the pre-debut identity driver and return its exit code.

    Deletes any existing artifact first, validates overrides and the
    cache DB scope, loads the dataset tables through the
    :mod:`drivers.evaluate` loaders, reads fixture page ids, fetches
    rosters through :func:`fetch_rosters`, runs
    :func:`decide_pre_debut`, and writes the D7 artifact atomically.

    Args:
        output_dir: Parent of the dataset version directory.
        version: Dataset version and default scope name.
        scope: Config event-scopes name for the cache DB (defaults to
            ``version``).
        cache_db: Explicit cache DB path (overrides the scope lookup).
        fixtures_path: Upcoming fixtures JSON path (default
            ``<output-dir>/<version>/upcoming_fixtures.json``).
        overrides_path: Overrides JSON path (default repo root).
        ttl_hours: Cache TTL in hours.
        max_fetches: Maximum team-page HTTP fetches.
        delay: Seconds between HTTP requests (clamped to the minimum).
        offline: Make zero HTTP requests.
        split_enabled: When ``False``, rule 5's ``new`` is disabled.
        now: Injectable clock returning the current datetime.
        fetch_page: Injectable team-page fetcher (``url -> html``);
            ``None`` uses :func:`scraper.vlr.fetch_page` with the
            scope's cache DB and ``force_refresh=True``.
        robots: Injectable robots parser fetcher; ``None`` uses
            :func:`scraper.vlr.fetch_robots_parser`.
        sleep: Injectable sleep callable.

    Returns:
        ``0`` on success, ``2`` on a usage/config/write error, or ``5``
        when vlr.gg blocked a request (the artifact is still written
        with the progress so far).

    Raises:
        Nothing for expected network/data failures; sqlite errors from
        the cache may propagate.
    """
    output_path = Path(output_dir)
    version_dir = output_path / version
    artifact_path = version_dir / ARTIFACT_FILENAME
    try:
        if artifact_path.exists():
            artifact_path.unlink()
    except OSError as exc:
        logger.error(
            "could not remove existing artifact %s: %s",
            artifact_path,
            exc,
        )
        return 2

    overrides_file = (
        Path(overrides_path)
        if overrides_path is not None
        else DEFAULT_OVERRIDES
    )
    try:
        overrides = load_pre_debut_overrides(overrides_file)
    except (OSError, ValueError) as exc:
        logger.error("invalid pre-debut overrides: %s", exc)
        return 2

    scope_name = scope if scope is not None else version
    if cache_db is None:
        try:
            scope_entry = config_module.ACTIVE.event_scopes.get(
                scope_name
            )
        except config_module.ConfigError as exc:
            logger.error("cannot load config: %s", exc)
            return 2
        if scope_entry is None:
            logger.error(
                "unknown scope %r and no --cache-db; cannot resolve "
                "the cache database",
                scope_name,
            )
            return 2
        cache_db_path = Path(scope_entry.cache_db)
    else:
        cache_db_path = Path(cache_db)

    try:
        matches_df = evaluate.load_matches_table(output_path, version)
        pms_df = evaluate.load_player_map_stats_table(
            output_path, version
        )
        identities_df = evaluate.load_identities_table(
            output_path, version
        )
    except (OSError, KeyError, ValueError) as exc:
        logger.error(
            "cannot read dataset tables for %s/%s: %s",
            output_path,
            version,
            exc,
        )
        return 2

    try:
        match_dates = asof.parse_date_column(matches_df["date"])
        lookup = identity_keys.build_page_key_lookup(
            matches_df, identities_df
        )
        identity_rosters = identity_last_rosters(
            matches_df, pms_df, identities_df
        )
        page_sides = page_latest_sides(matches_df, identities_df)
        keys_by_identity = identity_keys.identity_feature_keys(
            identities_df
        )
    except (KeyError, ValueError) as exc:
        logger.error("invalid dataset tables: %s", exc)
        return 2

    if len(match_dates) > 0:
        dataset_max_date: str | None = max(match_dates).isoformat()
    else:
        dataset_max_date = None
    computed_at = _format_timestamp(now())

    fixtures_file = (
        Path(fixtures_path)
        if fixtures_path is not None
        else version_dir / scrape_fixtures.UPCOMING_FIXTURES_FILENAME
    )
    page_ids, fixture_names = _read_fixture_teams(fixtures_file)

    if fetch_page is None:
        def _real_fetch(url: str) -> str:
            """Fetch one team page through the scope cache.

            Args:
                url: The team page URL.

            Returns:
                The page HTML string.

            Raises:
                vlr.VlrFetchError: If the request fails.
                vlr.VlrBlockedError: If vlr.gg blocks/rate-limits us.
            """
            return vlr.fetch_page(
                url,
                use_cache=True,
                force_refresh=True,
                db_path=cache_db_path,
            )

        fetch_callable = _real_fetch
    else:
        fetch_callable = fetch_page
    robots_callable = (
        robots if robots is not None else vlr.fetch_robots_parser
    )

    evidence, blocked = fetch_rosters(
        page_ids,
        cache_db=cache_db_path,
        ttl_hours=ttl_hours,
        max_fetches=max_fetches,
        delay=delay,
        offline=offline,
        fetch_page=fetch_callable,
        robots=robots_callable,
        sleep=sleep,
        now=now,
    )

    rosters: dict[str, Sequence[str] | None] = {}
    fetched_at: dict[str, str | None] = {}
    team_names: dict[str, str | None] = {}
    for page in page_ids:
        item = evidence.get(page, {})
        rosters[page] = item.get("roster")
        fetched_at[page] = item.get("roster_fetched_at")
        scraped = fixture_names.get(page)
        team_names[page] = scraped or item.get("team_name")

    entries = decide_pre_debut(
        page_ids,
        team_names,
        rosters,
        fetched_at,
        identity_rosters,
        page_sides,
        keys_by_identity,
        lookup,
        computed_at,
        overrides,
        split_enabled=split_enabled,
    )
    counts = {decision: 0 for decision in _DECISION_ORDER}
    for entry in entries:
        counts[entry["decision"]] = (
            counts.get(entry["decision"], 0) + 1
        )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": version,
        "computed_at": computed_at,
        "dataset_max_date": dataset_max_date,
        "split_enabled": split_enabled,
        "counts": counts,
        "entries": entries,
    }
    try:
        _write_artifact_atomic(artifact_path, payload)
    except (OSError, TypeError) as exc:
        logger.error(
            "could not write pre-debut artifact %s: %s",
            artifact_path,
            exc,
        )
        return 2

    logger.info(
        "pre-debut identities: pages=%d keep=%d continue=%d new=%d "
        "inconclusive=%d no_evidence=%d debut=%d ambiguous=%d "
        "conflict=%d override_unresolved=%d",
        len(entries),
        counts.get("keep", 0),
        counts.get("continue", 0),
        counts.get("new", 0),
        counts.get("inconclusive", 0),
        counts.get("no_evidence", 0),
        counts.get("debut", 0),
        counts.get("ambiguous", 0),
        counts.get("conflict", 0),
        counts.get("override_unresolved", 0),
    )
    return 5 if blocked else 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the resolve_pre_debut_identities.py command line.

    Args:
        argv: The argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version``, ``output_dir``,
        ``scope``, ``cache_db``, ``fixtures``, ``overrides``,
        ``ttl_hours``, ``max_fetches``, ``delay``, ``offline``,
        ``no_split`` and ``now`` attributes.

    Raises:
        SystemExit: On invalid arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Fetch live team-page rosters for the upcoming fixtures "
            "and write the pre-debut identity continuity artifact."
        )
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="dataset version subdirectory name (default: v1)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="parent directory for the version subdirectory (default: data)",
    )
    parser.add_argument(
        "--scope",
        default=None,
        help=(
            "config event_scopes name for the cache DB (default: "
            "--version)"
        ),
    )
    parser.add_argument(
        "--cache-db",
        default=None,
        help="explicit SQLite cache database path (overrides --scope)",
    )
    parser.add_argument(
        "--fixtures",
        default=None,
        help=(
            "explicit upcoming fixtures JSON path (default: "
            "<output-dir>/<version>/upcoming_fixtures.json)"
        ),
    )
    parser.add_argument(
        "--overrides",
        default=str(DEFAULT_OVERRIDES),
        help=(
            "pre-debut overrides JSON path (default: repo root "
            "pre_debut_identity_overrides.json)"
        ),
    )
    parser.add_argument(
        "--ttl-hours",
        type=_non_negative_float,
        default=DEFAULT_TTL_HOURS,
        help=(
            "cache TTL in hours before a team page is refetched "
            "(default: 48)"
        ),
    )
    parser.add_argument(
        "--max-fetches",
        type=_non_negative_int,
        default=DEFAULT_MAX_FETCHES,
        help="maximum team-page HTTP fetches per run (default: 64)",
    )
    parser.add_argument(
        "--delay",
        type=_non_negative_float,
        default=vlr.POLITE_DELAY_SECONDS,
        help=(
            "seconds slept before every HTTP request except the first "
            f"(default and minimum: {vlr.POLITE_DELAY_SECONDS})"
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="make zero HTTP requests; use cached pages regardless of TTL",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help=(
            "carry-over only: disable the rule-5 new-identity split "
            "before a team's first match"
        ),
    )
    parser.add_argument(
        "--now",
        type=_parse_now_arg,
        default=None,
        help="test hook: override the current UTC time with an ISO datetime",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pre-debut identity CLI.

    Parses arguments, configures logging, wires the real network seams
    and delegates to :func:`run_pre_debut`.

    Args:
        argv: The argument list to parse; ``None`` uses ``sys.argv[1:]``.

    Returns:
        The exit code from :func:`run_pre_debut`: ``0``, ``2`` or ``5``.

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.now is not None:
        fixed_now = args.now

        def _fixed_now() -> datetime:
            """Return the fixed ``--now`` value.

            Returns:
                The parsed fixed datetime.

            Raises:
                Nothing.
            """
            return fixed_now

        now_fn = _fixed_now
    else:
        now_fn = _utc_now
    return run_pre_debut(
        output_dir=args.output_dir,
        version=args.version,
        scope=args.scope,
        cache_db=args.cache_db,
        fixtures_path=args.fixtures,
        overrides_path=args.overrides,
        ttl_hours=args.ttl_hours,
        max_fetches=args.max_fetches,
        delay=args.delay,
        offline=args.offline,
        split_enabled=not args.no_split,
        now=now_fn,
    )


if __name__ == "__main__":
    sys.exit(main())
