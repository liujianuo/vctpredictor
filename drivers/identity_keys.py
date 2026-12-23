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

import json
import logging
import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from utils import asof

logger = logging.getLogger(__name__)

_ID_COLUMNS = ("match_id", "side", "team_id", "team_identity_id")
_MATCH_ID_COLUMNS = ("match_id", "team1_id", "team2_id")
_DECISIONS_WITH_KEY = ("continue", "new")


@dataclass(frozen=True)
class PreDebutEntry:
    """One validated pre-debut identity artifact entry (M55a D12).

    Attributes:
        page_id: The numeric vlr.gg team page id string.
        decision: The entry's decision string (``continue``/``new`` or a
            no-override decision such as ``keep``/``debut``).
        key: The override feature key for a ``continue``/``new`` entry,
            or ``None`` for every other decision.
        page_last_side: The parsed timestamp of the page's latest side
            in the dataset when the artifact was computed, or ``None``
            when the page had no history.
    """

    page_id: str
    decision: str
    key: str | None
    page_last_side: pd.Timestamp | None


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


def load_pre_debut_entries(
    path: str | Path,
) -> dict[str, PreDebutEntry]:
    """Load and structurally validate a pre-debut identity artifact.

    The file is the M55a D7 schema (``schema_version`` 1 plus an
    ``entries`` list). Each entry must be an object with a digit-only
    unique string ``page_id``, a non-empty string ``decision``, a
    non-empty string ``key`` iff the decision is ``continue`` or
    ``new`` (otherwise the key must be absent or ``null``), and a
    parseable ISO datetime string or ``null`` ``page_last_side``.

    Args:
        path: The artifact file path.

    Returns:
        A dict keyed by ``page_id`` mapping to :class:`PreDebutEntry`.

    Raises:
        FileNotFoundError: If the file does not exist (propagated).
        ValueError: If the JSON is malformed or any structural check
            fails (unknown schema version, non-list entries, non-digit
            or duplicate page id, missing/unknown key shape, or an
            unparseable ``page_last_side``).
        OSError: If the file cannot be read (propagated).
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("pre-debut artifact schema_version must be 1")
    entries = raw.get("entries")
    if not isinstance(entries, list):
        raise ValueError(  # noqa: TRY004 - structural schema error
            "pre-debut artifact entries must be a list"
        )

    out: dict[str, PreDebutEntry] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004 - structural schema error
                f"pre-debut entries[{index}] must be an object"
            )
        page_id = entry.get("page_id")
        if (
            not isinstance(page_id, str)
            or not page_id
            or not page_id.isdigit()
            or not page_id.isascii()
        ):
            raise ValueError(
                f"pre-debut entries[{index}] page_id must be digits"
            )
        decision = entry.get("decision")
        if not isinstance(decision, str) or not decision.strip():
            raise ValueError(
                f"pre-debut entries[{index}] decision missing"
            )
        key = entry.get("key")
        if decision in _DECISIONS_WITH_KEY:
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"pre-debut entries[{index}] {decision} needs a key"
                )
        elif key is not None:
            raise ValueError(
                f"pre-debut entries[{index}] decision {decision!r} "
                "must not carry a key"
            )
        raw_side = entry.get("page_last_side")
        if raw_side is None:
            page_last_side = None
        else:
            if not isinstance(raw_side, str) or not raw_side.strip():
                raise ValueError(
                    f"pre-debut entries[{index}] page_last_side must "
                    "be an ISO string or null"
                )
            try:
                page_last_side = pd.Timestamp(raw_side)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"pre-debut entries[{index}] page_last_side is "
                    f"not parseable: {raw_side!r}"
                ) from exc
            if pd.isna(page_last_side):
                raise ValueError(
                    f"pre-debut entries[{index}] page_last_side is "
                    f"not parseable: {raw_side!r}"
                )
        if page_id in out:
            raise ValueError(
                f"pre-debut entries[{index}] duplicates page {page_id}"
            )
        out[page_id] = PreDebutEntry(
            page_id=page_id,
            decision=decision,
            key=key,
            page_last_side=page_last_side,
        )
    return out


def applicable_pre_debut_keys(
    entries: Mapping[str, PreDebutEntry] | None,
    lookup: Mapping[str, list[tuple[pd.Timestamp, str, str]]],
    known_keys: Collection[str],
) -> dict[str, str]:
    """Filter pre-debut entries into the page→key overrides to apply (D6).

    Only ``continue``/``new`` entries carry an override. An entry is
    dropped (with one WARNING) when the page's latest lookup date is
    not equal to the entry's recorded ``page_last_side`` (new data
    arrived after the artifact was computed, so the resolver's real
    decision now wins), or when a ``continue`` entry's key is not among
    the current feature keys (a dangling target identity).

    Args:
        entries: The validated artifact entries keyed by page id, or
            ``None`` for no overrides.
        lookup: The page-key lookup from
            :func:`build_page_key_lookup` for the consuming dataset.
        known_keys: The current identity feature keys (e.g. the values
            of :func:`identity_feature_keys`).

    Returns:
        A ``page_id -> key`` dict containing only the applicable
        ``continue``/``new`` overrides. Empty when ``entries`` is
        ``None`` or nothing applies.

    Raises:
        Nothing.
    """
    if not entries:
        return {}
    out: dict[str, str] = {}
    for page_id, entry in entries.items():
        if entry.decision not in _DECISIONS_WITH_KEY:
            continue
        page_entries = lookup.get(str(page_id), [])
        latest_ts = (
            max(item[0] for item in page_entries)
            if page_entries
            else None
        )
        expected = entry.page_last_side
        if latest_ts != expected:
            logger.warning(
                "pre-debut override for page %s dropped: page latest "
                "side %s != artifact page_last_side %s",
                page_id,
                latest_ts,
                expected,
            )
            continue
        if entry.decision == "continue" and entry.key not in known_keys:
            logger.warning(
                "pre-debut override for page %s dropped: key %s is "
                "not a current identity feature key",
                page_id,
                entry.key,
            )
            continue
        assert entry.key is not None
        out[str(page_id)] = entry.key
    return out


def feature_key_for_page(
    page_id: str,
    as_of_date: str,
    lookup: dict[str, list[tuple[pd.Timestamp, str, str]]],
    pre_debut: Mapping[str, str] | None = None,
) -> str:
    """Map one queried page id to its identity key at an as-of date (D5).

    Rule 1: a side dated exactly ``as_of_date`` wins (the match itself);
    rule 1b: when ``pre_debut`` carries an override for the page and
    every lookup entry of that page is dated strictly before
    ``as_of_date`` (including no entries at all), the override key is
    returned; rule 2: otherwise the page's latest side strictly before
    the date; rule 3: with no history the page id is returned
    unchanged. ``pre_debut=None`` (the default) makes the function
    byte-identical to its pre-M55a behaviour.

    Rule 1 compares *parsed* timestamps, while P17b's
    ``_matches_with_pending_fixture`` same-date check compares raw date
    strings; they agree on v1's uniform second-precision format.

    Args:
        page_id: The queried vlr.gg page id.
        as_of_date: The as-of ISO-8601 timestamp (naive UTC).
        lookup: The lookup from :func:`build_page_key_lookup`.
        pre_debut: Optional ``page_id -> override key`` mapping from
            :func:`applicable_pre_debut_keys`; ``None`` disables the
            rule-1b override.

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

    if (
        pre_debut is not None
        and str(page_id) in pre_debut
        and all(ts < asof_ts for ts, _match_id, _key in entries)
    ):
        return pre_debut[str(page_id)]

    latest: str | None = None
    for ts, _match_id, key in entries:
        if ts < asof_ts:
            latest = key
        else:
            break

    if latest is not None:
        return latest
    return str(page_id)
