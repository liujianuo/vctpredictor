"""M43d2 identity feature keys: re-key matches for team-identity features.

The standing "team identity continuity" definition requires every
team-level feature to key on the three-player-rule identity, not the
vlr.gg page id. This module holds the pure helpers that join
``matches.parquet`` with ``team_identities.parquet`` and produce a
re-keyed copy of ``matches`` whose ``team1_id``/``team2_id`` columns hold
identity *feature keys*.

Key rule (D3): an identity whose every side sits on exactly one page and
whose page hosts exactly one identity collapses to the raw page id; any
rebrand, split, teardown or page-sharing identity keeps its
``team_identity_id`` (which always contains ``@``). When every identity
maps 1:1 to a page, the re-keyed frame is byte-identical to the input.

This module is not a CLI, and it must live under ``drivers/`` (not
``utils/``) because the helpers parse dates through ``utils.asof`` and
the module-boundary rule forbids lateral ``utils -> utils`` method
imports.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from utils import asof

_ID_COLUMNS = ("match_id", "side", "team_id", "team_identity_id")
_MATCH_ID_COLUMNS = ("match_id", "team1_id", "team2_id")


def _norm(value: Any) -> str | None:
    """Normalise a possibly-null team id to ``str | None``.

    Args:
        value: A ``team_id`` value (a string, or a null ``None``/``NaN``).

    Returns:
        ``str(value)`` for a non-null value, ``None`` for a null value.

    Raises:
        Nothing.
    """
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def identity_feature_keys(identities_df: pd.DataFrame) -> dict[str, str]:
    """Map each ``team_identity_id`` to its feature key (D3).

    An identity collapses to its single page id only when every one of
    its sides appears under exactly one page *and* that page hosts only
    that identity; otherwise it keeps ``team_identity_id``. Collapsed
    (page) and uncollapsed (``@``-containing) keys are disjoint by
    construction, which is asserted.

    Args:
        identities_df: The ``team_identities`` table (columns
            ``match_id``, ``side``, ``team_id``, ``team_identity_id``).

    Returns:
        A dict mapping ``team_identity_id`` to its feature key.

    Raises:
        AssertionError: If a collapsed key collides with an uncollapsed
            key or two identities map to the same key (a contract bug).
    """
    id_to_pages: dict[str, set[str]] = {}
    page_to_ids: dict[str, set[str]] = {}
    for _, row in identities_df.iterrows():
        identity_id = str(row["team_identity_id"])
        page = _norm(row["team_id"])
        if page is not None:
            id_to_pages.setdefault(identity_id, set()).add(page)
            page_to_ids.setdefault(page, set()).add(identity_id)

    keys: dict[str, str] = {}
    for identity_id, pages in id_to_pages.items():
        if len(pages) == 1:
            page = next(iter(pages))
            if len(page_to_ids[page]) == 1:
                keys[identity_id] = page
                continue
        keys[identity_id] = identity_id

    collapsed = {key for key in keys.values() if "@" not in key}
    uncollapsed = {key for key in keys.values() if "@" in key}
    assert not (collapsed & uncollapsed), "identity keys collide"
    assert len(set(keys.values())) == len(keys), "duplicate identity keys"
    return keys


def rekey_matches(
    matches_df: pd.DataFrame, identities_df: pd.DataFrame
) -> pd.DataFrame:
    """Validate and re-key a ``matches`` table by identity feature key.

    Validates strictly (D4) — the identity table must carry exactly one
    row per ``(match_id, side ∈ {1,2})`` of ``matches``, no extra
    ``match_id``s, and each side's ``team_id`` must equal the matches
    row's ``teamN_id`` — then returns a copy of ``matches`` whose
    ``team1_id``/``team2_id`` hold the D3 feature keys. The copy
    preserves dtype, index and column order, and equals the input in the
    1:1 case.

    Args:
        matches_df: The raw ``matches`` table (page-id keyed).
        identities_df: The ``team_identities`` table.

    Returns:
        The re-keyed ``matches`` DataFrame.

    Raises:
        KeyError: If a required column is absent.
        ValueError: If the identity table has a missing/duplicate side
            row, an extra ``match_id``, or a ``team_id`` mismatch.
    """
    asof.require_columns(
        identities_df, _ID_COLUMNS, "team_identities"
    )
    asof.require_columns(matches_df, _MATCH_ID_COLUMNS, "matches")

    ident: dict[tuple[str, int], tuple[str | None, str]] = {}
    for _, row in identities_df.iterrows():
        key = (str(row["match_id"]), int(row["side"]))
        if key in ident:
            raise ValueError(
                f"team_identities has duplicate rows for {key!r}"
            )
        ident[key] = (_norm(row["team_id"]), str(row["team_identity_id"]))

    match_ids = {str(m) for m in matches_df["match_id"]}
    for (match_id, side) in ident:
        if match_id not in match_ids:
            raise ValueError(
                f"team_identities has extra match_id {match_id!r}"
            )

    out = matches_df.copy()
    for idx, row in matches_df.iterrows():
        match_id = str(row["match_id"])
        for side, col in ((1, "team1_id"), (2, "team2_id")):
            key = (match_id, side)
            if key not in ident:
                raise ValueError(
                    f"team_identities missing row for {key!r}"
                )
            stored, _identity_id = ident[key]
            if stored != _norm(row[col]):
                raise ValueError(
                    f"team_identities team_id mismatch for {key!r}: "
                    f"{stored!r} != {_norm(row[col])!r}"
                )

    keys = identity_feature_keys(identities_df)
    for idx, row in matches_df.iterrows():
        match_id = str(row["match_id"])
        out.at[idx, "team1_id"] = keys[ident[(match_id, 1)][1]]
        out.at[idx, "team2_id"] = keys[ident[(match_id, 2)][1]]
    return out


def build_page_key_lookup(
    matches_df: pd.DataFrame, identities_df: pd.DataFrame
) -> dict[str, list[tuple[pd.Timestamp, str, str]]]:
    """Build a page-id → key history lookup for :func:`feature_key_for_page`.

    Each page maps to its chronological list of ``(date, match_id,
    key)`` entries (sorted by ``(date, match_id)``), so a query can find
    the key a page carries at a given as-of date.

    Args:
        matches_df: The raw ``matches`` table (page-id keyed).
        identities_df: The ``team_identities`` table.

    Returns:
        A dict mapping page id to its sorted history list.

    Raises:
        KeyError: If ``matches_df`` or ``identities_df`` lacks a
            required column (from ``utils.asof.parse_date_column`` /
            :func:`identity_feature_keys`).
        ValueError: If a date is null/unparseable (from
            ``utils.asof.parse_date_column``).
    """
    keys = identity_feature_keys(identities_df)
    dates = asof.parse_date_column(matches_df["date"])
    ident_key: dict[tuple[str, int], str] = {}
    for _, row in identities_df.iterrows():
        ident_key[(str(row["match_id"]), int(row["side"]))] = keys[
            str(row["team_identity_id"])
        ]

    lookup: dict[str, list[tuple[pd.Timestamp, str, str]]] = {}
    for position, (_, row) in enumerate(matches_df.iterrows()):
        match_id = str(row["match_id"])
        ts = dates.iloc[position]
        for side, col in ((1, "team1_id"), (2, "team2_id")):
            page = _norm(row[col])
            if page is None:
                continue
            lookup.setdefault(page, []).append(
                (ts, match_id, ident_key[(match_id, side)])
            )
    for page, entries in lookup.items():
        entries.sort(key=lambda entry: (entry[0], entry[1]))
    return lookup


def feature_key_for_page(
    page_id: str,
    as_of_date: str,
    lookup: dict[str, list[tuple[pd.Timestamp, str, str]]],
) -> str:
    """Map one queried page id to its identity key at an as-of date (D5).

    Rule 1: a side dated exactly ``as_of_date`` wins (the match itself);
    rule 2: otherwise the page's latest side strictly before the date;
    rule 3: with no history the page id is returned unchanged.

    Rule 1 compares *parsed* timestamps, while P17b's
    ``_matches_with_pending_fixture`` same-date check compares raw date
    strings; they agree on v1's uniform second-precision format.

    Args:
        page_id: The queried vlr.gg page id.
        as_of_date: The as-of ISO-8601 timestamp (naive UTC).
        lookup: The lookup from :func:`build_page_key_lookup`.

    Returns:
        The feature key string.

    Raises:
        ValueError: If ``as_of_date`` is unparseable (from
            :func:`utils.asof.parse_query_date`).
    """
    asof_ts = asof.parse_query_date(as_of_date)
    entries = lookup.get(str(page_id), [])

    for ts, _match_id, key in entries:
        if ts == asof_ts:
            return key

    latest: str | None = None
    for ts, _match_id, key in entries:
        if ts < asof_ts:
            latest = key
        else:
            break

    if latest is not None:
        return latest
    return str(page_id)
