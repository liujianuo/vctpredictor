"""Season/region column helpers (roadmap M44).

Pure, model-free data helpers that derive the integer ``season`` and
defaulted ``region`` columns M44 adds to the materialised dataset and
then threads through ``labels.parquet`` and ``splits.parquet``. The
season rule (roadmap M44 D1) is:

1. If the event name carries exactly one distinct ``20xx`` year token
   (VCT names its season in the event title), that token is the
   season. Source: ``event_name``.
2. Otherwise, if the match date is set, the date's year is the season.
   Source: ``date``.
3. Otherwise the season is null. Source: ``missing``.

Eras are deliberately *not* a season source: an era such as
``2025-offseason`` runs from 2025-11-04 into 2026-01-09, so era
boundaries do not line up with seasons.

This module imports nothing from ``utils/``, ``features/``, ``models/``
or any other repo module — only stdlib, pandas and numpy — so it is a
genuine leaf utility under the module-boundary DAG. ``drivers/`` may
import it; drivers must not import each other's helpers.
"""

from __future__ import annotations

import re

import pandas as pd

SEASON_COL = "season"
REGION_COL = "region"

# A year token is exactly a standalone 20xx (not part of a longer digit
# run), so "2024" in "Champions Tour 2024" matches but "2024" inside
# "12024" does not.
_SEASON_TOKEN_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")


def season_from_event_name(event_name) -> int | None:
    """Extract the season year from an event name.

    Applies the D1 rule's first branch: the year is taken from the
    event title only when it carries exactly one distinct ``20xx``
    token, so a title with no year or with two different years (e.g. a
    split spanning the new year) yields ``None`` rather than guessing.
    The same token repeated is one distinct token and is accepted.

    Args:
        event_name: The event name to scan. A non-string (e.g.
            ``None``) returns ``None`` rather than raising.

    Returns:
        The season year as an ``int`` when exactly one distinct
        ``20xx`` token is present, otherwise ``None``.

    Raises:
        Nothing.
    """
    if not isinstance(event_name, str):
        return None
    tokens = _SEASON_TOKEN_RE.findall(event_name)
    distinct = set(tokens)
    if len(distinct) == 1:
        return int(distinct.pop())
    return None


def derive_season(event_name, match_date) -> tuple[int | None, str]:
    """Derive a match's season and its source label under the D1 rule.

    The three branches are applied in order: the event-name year token,
    then the match date's year, then null. The caller that also needs
    to flag a token/date disagreement (roadmap M44 D5) compares the
    returned season against ``match_date.year`` when the source is
    ``"event_name"``; this function only reports which branch won.

    Args:
        event_name: The event name (any type; a non-string is treated
            as "no token").
        match_date: The match's naive-UTC ``datetime``, or ``None``.
            Only ``.year`` is read.

    Returns:
        A tuple ``(season, source)`` where ``season`` is the ``int``
        year or ``None`` and ``source`` is one of ``"event_name"``,
        ``"date"`` or ``"missing"``.

    Raises:
        Nothing.
    """
    season = season_from_event_name(event_name)
    if season is not None:
        return season, "event_name"
    if match_date is not None:
        return match_date.year, "date"
    return None, "missing"


def attach_season_region(
    df: pd.DataFrame,
    matches_df: pd.DataFrame,
    id_col: str = "match_id",
) -> pd.DataFrame:
    """Left-attach ``season``/``region`` from the matches table onto a table.

    Adds the two trailing columns to ``df`` by ``id_col`` through a
    left merge, so ``df``'s row order and length are preserved exactly
    and a row whose id is absent from ``matches_df`` gets null season
    and region (in real data maps/labels/splits always come from the
    same materialise run, so the unknown-id case does not occur, but it
    is deliberately not an error).

    A stale matches table (one materialised before M44, lacking the two
    columns) raises :class:`KeyError` telling the caller to re-run
    ``materialize`` — the drivers never fill in defaults on their own,
    because a silently null season would corrupt every downstream
    season-scoped consumer.

    Args:
        df: The table to attach to (e.g. the labels or splits frame).
            Must have an ``id_col`` column.
        matches_df: The materialised ``matches`` table, which must have
            ``id_col``, ``season`` and ``region`` columns and no
            duplicate ``id_col`` values (a duplicate would fan the
            merge out).
        id_col: The join key column name (default ``"match_id"``).

    Returns:
        A new ``pandas.DataFrame`` with ``df``'s rows in the same order
        plus the two trailing ``season`` and ``region`` columns.

    Raises:
        KeyError: If ``df`` lacks ``id_col``, or ``matches_df`` lacks
            ``id_col``/``season``/``region`` (the latter carrying a
            "re-run materialize" message).
        ValueError: If ``matches_df`` has duplicate ``id_col`` values.
    """
    if id_col not in df.columns:
        raise KeyError(f"input table is missing the {id_col!r} column")
    required = {id_col, SEASON_COL, REGION_COL}
    missing = required - set(matches_df.columns)
    if missing:
        raise KeyError(
            "matches table is missing column(s) "
            f"{sorted(missing)}; re-run "
            "`python -m drivers.materialize --version <v>` to "
            "materialise the season/region columns"
        )
    if matches_df[id_col].duplicated().any():
        raise ValueError(
            f"matches table has duplicate {id_col!r} values; the "
            "season/region merge cannot fan out"
        )
    return df.merge(
        matches_df[[id_col, SEASON_COL, REGION_COL]],
        on=id_col,
        how="left",
    )
