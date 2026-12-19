"""Committed results archive for retrospective Champions forecasts (P32).

CI never has the ``data/world2026`` tables (they are gitignored and never
scraped there), so the export cannot build a Champions completed-match
record from the version tables. This module owns the committed frozen
archive, ``data/<version>/results_archive.json``, which carries the
actual result rows (matches, maps, veto actions), the resolved veto-tag
maps and human-readable no-forecast notes for the archived matches.

The archive is deterministic: rows sort by ``(date, match_id)`` for
matches, ``(match_id, map_index)`` for maps and ``(match_id, step_index)``
for veto actions; all values are JSON-native (numpy scalars become
Python scalars, null/NaN become ``null``) and no timestamps or commit
SHAs are stored, so rebuilding from the same tables yields identical
bytes.

This is a presentation module: its imports are limited to the
standard library, ``pandas`` and ``utils.asof``. Sibling presentation
modules are not needed (the small ``MATCH_COLUMNS`` constant is
defined locally).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from utils import asof

# The archive filename under <output-dir>/<version>/.
ARCHIVE_FILENAME = "results_archive.json"

# The archive format version stored as the top-level archive_schema key.
ARCHIVE_SCHEMA = 1

# The exact top-level key set the archive must carry.
ARCHIVE_KEYS = frozenset({
    "archive_schema",
    "source",
    "matches",
    "maps",
    "veto_actions",
    "abbreviation_to_id",
    "no_forecast_notes",
})

# The matches columns frozen into each archive match row.
MATCH_COLUMNS = (
    "match_id",
    "event_name",
    "date",
    "team1_id",
    "team1_name",
    "team2_id",
    "team2_name",
    "team1_score",
    "team2_score",
    "best_of",
    "status",
)

# Optional additive match columns (M47.1d): emitted only when present
# in the source matches table, and filled with None on parse when a
# row lacks them.
OPTIONAL_MATCH_COLUMNS = ("series_stage",)

# Columns that carry match/team ids and must be strings in the payload.
_MATCH_ID_COLUMNS = ("match_id", "team1_id", "team2_id")


def _json_native(value):
    """Convert a table cell to a JSON-native Python scalar.

    Numpy scalars become Python scalars via ``.item()``; ``None``,
    NaN/NA and ``math.nan`` become ``None``; dates and datetimes become
    ISO strings; plain JSON scalars pass through unchanged.

    Args:
        value: The raw cell value from a pandas row.

    Returns:
        A JSON-serializable Python scalar or ``None``.

    Raises:
        Nothing.
    """
    if value is None:
        return None
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if not hasattr(missing, "__len__"):
        try:
            if bool(missing):
                return None
        except (TypeError, ValueError):
            pass
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (str, int, float)):
        return value
    return str(value)


def _sort_index(row: dict, column: str) -> int:
    """Return a comparable integer sort key for a row's index column.

    Args:
        row: One converted row dict.
        column: The index column name (e.g. ``map_index``).

    Returns:
        ``int(row[column])`` when present and coercible, else ``0``.

    Raises:
        Nothing.
    """
    raw = row.get(column)
    if raw is None:
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def build_archive_payload(
    matches_df,
    maps_df,
    veto_df,
    abbreviation_to_id: dict,
    *,
    match_ids,
    source: dict,
    no_forecast_notes: dict,
) -> dict:
    """Build a results-archive payload from the source tables.

    Subsets the matches, maps and veto tables to ``match_ids``, converts
    every value to JSON-native Python scalars (coercing ids to strings),
    sorts the rows deterministically and returns the full archive dict.

    Args:
        matches_df: The source matches table (must carry every
            :data:`MATCH_COLUMNS` column). Each
            :data:`OPTIONAL_MATCH_COLUMNS` column present is emitted
            as ``_json_native(row[col])`` (NA becomes ``None``);
            absent optional columns are omitted so the payload stays
            byte-identical to before.
        maps_df: The source maps table (every column is archived).
        veto_df: The source veto-actions table (every column is
            archived).
        abbreviation_to_id: The per-match veto tag -> team id mapping
            (entries for matches outside ``match_ids`` are dropped).
        match_ids: The match ids to archive (keyword-only).
        source: The source provenance dict (keyword-only; version, event
            names and table hashes, no timestamps).
        no_forecast_notes: The match_id -> reason string mapping for
            archived matches without a retrospective forecast
            (keyword-only).

    Returns:
        The archive payload dict with exactly :data:`ARCHIVE_KEYS` keys.

    Raises:
        ValueError: If any requested id is missing from ``matches_df``;
            if a selected match's status is not ``"completed"``; or if a
            selected match with veto rows has no entry in
            ``abbreviation_to_id``.
        KeyError: If ``matches_df`` lacks a required column (from
            :func:`utils.asof.require_columns`).
    """
    asof.require_columns(matches_df, MATCH_COLUMNS, "matches_df")
    requested_ids = [str(mid) for mid in match_ids]
    requested_set = set(requested_ids)
    match_id_column = matches_df["match_id"].astype(str)
    present_ids = set(match_id_column)
    missing = sorted(requested_set - present_ids)
    if missing:
        raise ValueError(
            f"archive match_id(s) missing from matches_df: {missing}"
        )
    selected_matches = matches_df[
        match_id_column.isin(requested_set)
    ]
    match_rows: list[dict] = []
    for _, row in selected_matches.iterrows():
        converted = {
            column: _json_native(row[column])
            for column in MATCH_COLUMNS
        }
        for column in OPTIONAL_MATCH_COLUMNS:
            if column in matches_df.columns:
                converted[column] = _json_native(row[column])
        match_id = str(converted["match_id"])
        if converted["status"] != "completed":
            raise ValueError(
                f"archive match {match_id!r} has status "
                f"{converted['status']!r}, expected 'completed'"
            )
        converted["match_id"] = match_id
        converted["team1_id"] = str(converted["team1_id"])
        converted["team2_id"] = str(converted["team2_id"])
        match_rows.append(converted)
    match_rows.sort(
        key=lambda row: (str(row["date"]), str(row["match_id"]))
    )

    def _subset_rows(df) -> list[dict]:
        """Convert and subset one table's rows to the requested ids.

        Args:
            df: The source table.

        Returns:
            A list of JSON-native row dicts with string ids.

        Raises:
            ValueError: If a non-empty table lacks ``match_id``.
        """
        if len(df) == 0:
            return []
        if "match_id" not in df.columns:
            raise ValueError(
                "archive source table is non-empty but lacks a "
                "match_id column"
            )
        mask = df["match_id"].astype(str).isin(requested_set)
        rows: list[dict] = []
        for _, row in df[mask].iterrows():
            converted = {
                str(column): _json_native(row[column])
                for column in df.columns
            }
            converted["match_id"] = str(converted["match_id"])
            rows.append(converted)
        return rows

    map_rows = _subset_rows(maps_df)
    map_rows.sort(
        key=lambda row: (
            str(row["match_id"]),
            _sort_index(row, "map_index"),
        )
    )
    veto_rows = _subset_rows(veto_df)
    veto_rows.sort(
        key=lambda row: (
            str(row["match_id"]),
            _sort_index(row, "step_index"),
        )
    )
    veto_match_ids = {str(row["match_id"]) for row in veto_rows}
    abbreviation_payload: dict[str, dict[str, str]] = {}
    for match_id in sorted(requested_set):
        if match_id in veto_match_ids and match_id not in abbreviation_to_id:
            raise ValueError(
                f"match {match_id!r} has veto rows but no "
                "abbreviation_to_id entry"
            )
        if match_id in abbreviation_to_id:
            abbreviation_payload[match_id] = {
                str(tag): str(team_id)
                for tag, team_id in abbreviation_to_id[match_id].items()
            }
    notes_payload = {
        str(match_id): str(note)
        for match_id, note in no_forecast_notes.items()
    }
    return {
        "archive_schema": ARCHIVE_SCHEMA,
        "source": source,
        "matches": match_rows,
        "maps": map_rows,
        "veto_actions": veto_rows,
        "abbreviation_to_id": abbreviation_payload,
        "no_forecast_notes": notes_payload,
    }


def serialize_archive(payload: dict) -> str:
    """Serialize an archive payload to its canonical text.

    Uses ``json.dumps(payload, sort_keys=True, indent=1,
    ensure_ascii=False) + "\\n"`` so rebuilding from the same tables
    yields byte-identical output.

    Args:
        payload: The archive payload dict.

    Returns:
        The canonical serialized archive text.

    Raises:
        TypeError: If ``payload`` is not JSON-serializable (propagated
            from :func:`json.dumps`).
    """
    return (
        json.dumps(
            payload, sort_keys=True, indent=1, ensure_ascii=False
        )
        + "\n"
    )


@dataclass(frozen=True)
class ResultsArchive:
    """Parsed, validated results archive.

    Attributes:
        source: The source provenance dict.
        matches_df: The archived matches rows as a DataFrame.
        maps_df: The archived maps rows as a DataFrame.
        veto_df: The archived veto-actions rows as a DataFrame.
        abbreviation_to_id: Per-match veto tag -> team id maps.
        no_forecast_notes: Per-match human-readable no-forecast reasons.
    """

    source: dict
    matches_df: pd.DataFrame
    maps_df: pd.DataFrame
    veto_df: pd.DataFrame
    abbreviation_to_id: dict[str, dict[str, str]]
    no_forecast_notes: dict[str, str]

    @property
    def match_ids(self) -> list[str]:
        """Return the archived match ids in sorted string order.

        Returns:
            A sorted list of archived ``match_id`` strings.

        Raises:
            Nothing.
        """
        if "match_id" not in self.matches_df.columns:
            return []
        return sorted(
            str(value) for value in self.matches_df["match_id"].tolist()
        )


def _coerce_id_columns(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Coerce the given id columns of a DataFrame to strings.

    Args:
        df: The DataFrame to copy and coerce.
        columns: The id column names to coerce when present.

    Returns:
        A new DataFrame with those columns cast to ``str``.

    Raises:
        Nothing.
    """
    coerced = df.copy()
    for column in columns:
        if column in coerced.columns:
            coerced[column] = coerced[column].astype(str)
    return coerced


def parse_archive(payload: dict) -> ResultsArchive:
    """Strictly validate a parsed archive payload.

    Args:
        payload: The ``json.loads`` result of an archive file.

    Returns:
        A :class:`ResultsArchive` with the parsed tables and mappings.

    Raises:
        ValueError: If the top-level key set is not exactly
            :data:`ARCHIVE_KEYS`; if ``archive_schema`` is not ``1``;
            if a match row misses a :data:`MATCH_COLUMNS` key; if a
            match row's optional ``series_stage`` is neither a string
            nor ``None``; if
            ``match_id`` values repeat; if a match is not ``completed``;
            if a map/veto row references an unarchived match; if an
            ``abbreviation_to_id`` entry does not resolve to the match's
            own two team ids; or if a ``no_forecast_notes`` key is not an
            archived match id.
    """
    if not isinstance(payload, dict):
        raise ValueError(  # noqa: TRY004
            f"archive payload must be a JSON object, got "
            f"{type(payload).__name__}"
        )
    keys = set(payload)
    if keys != ARCHIVE_KEYS:
        raise ValueError(
            f"archive payload has keys {sorted(keys)}; expected exactly "
            f"{sorted(ARCHIVE_KEYS)}"
        )
    if payload["archive_schema"] != ARCHIVE_SCHEMA:
        raise ValueError(
            f"archive_schema {payload['archive_schema']!r}; expected "
            f"{ARCHIVE_SCHEMA}"
        )
    match_rows = payload["matches"]
    if not isinstance(match_rows, list):
        raise ValueError(  # noqa: TRY004
            "archive matches must be a list"
        )
    seen_ids: set[str] = set()
    pairs: dict[str, set[str]] = {}
    raw_match_rows: list[dict] = []
    for index, row in enumerate(match_rows):
        if not isinstance(row, dict):
            raise ValueError(  # noqa: TRY004
                f"archive match row {index} is not a JSON object"
            )
        missing_columns = [
            col for col in MATCH_COLUMNS if col not in row
        ]
        if missing_columns:
            raise ValueError(
                f"archive match row {index} is missing column(s): "
                f"{missing_columns}"
            )
        match_id = str(row["match_id"])
        if match_id in seen_ids:
            raise ValueError(
                f"archive has duplicate match_id {match_id!r}"
            )
        seen_ids.add(match_id)
        if row["status"] != "completed":
            raise ValueError(
                f"archive match {match_id!r} has status "
                f"{row['status']!r}, expected 'completed'"
            )
        if "series_stage" in row:
            stage = row["series_stage"]
            if stage is not None and not isinstance(stage, str):
                raise ValueError(
                    f"archive match {match_id!r} series_stage must "
                    f"be a string or null, got {stage!r}"
                )
        pairs[match_id] = {
            str(row["team1_id"]),
            str(row["team2_id"]),
        }
        row_copy = dict(row)
        for column in OPTIONAL_MATCH_COLUMNS:
            row_copy.setdefault(column, None)
        raw_match_rows.append(row_copy)

    map_rows = payload["maps"]
    if not isinstance(map_rows, list):
        raise ValueError(  # noqa: TRY004
            "archive maps must be a list"
        )
    for index, row in enumerate(map_rows):
        if not isinstance(row, dict) or "match_id" not in row:
            raise ValueError(
                f"archive map row {index} lacks a match_id"
            )
        if str(row["match_id"]) not in seen_ids:
            raise ValueError(
                f"archive map row {index} references unarchived "
                f"match_id {row['match_id']!r}"
            )
    veto_rows = payload["veto_actions"]
    if not isinstance(veto_rows, list):
        raise ValueError(  # noqa: TRY004
            "archive veto_actions must be a list"
        )
    for index, row in enumerate(veto_rows):
        if not isinstance(row, dict) or "match_id" not in row:
            raise ValueError(
                f"archive veto row {index} lacks a match_id"
            )
        if str(row["match_id"]) not in seen_ids:
            raise ValueError(
                f"archive veto row {index} references unarchived "
                f"match_id {row['match_id']!r}"
            )

    raw_abbreviation = payload["abbreviation_to_id"]
    if not isinstance(raw_abbreviation, dict):
        raise ValueError(  # noqa: TRY004
            "archive abbreviation_to_id must be an object"
        )
    abbreviation_to_id: dict[str, dict[str, str]] = {}
    for raw_match_id, mapping in raw_abbreviation.items():
        match_id = str(raw_match_id)
        if match_id not in seen_ids:
            raise ValueError(
                f"archive abbreviation_to_id references unarchived "
                f"match_id {match_id!r}"
            )
        if not isinstance(mapping, dict):
            raise ValueError(  # noqa: TRY004
                f"archive abbreviation_to_id[{match_id!r}] must be an "
                "object"
            )
        converted = {
            str(tag): str(team_id)
            for tag, team_id in mapping.items()
        }
        if set(converted.values()) != pairs[match_id]:
            raise ValueError(
                f"archive abbreviation_to_id[{match_id!r}] resolves to "
                f"{sorted(set(converted.values()))}; expected the "
                f"match's teams {sorted(pairs[match_id])}"
            )
        abbreviation_to_id[match_id] = converted

    raw_notes = payload["no_forecast_notes"]
    if not isinstance(raw_notes, dict):
        raise ValueError(  # noqa: TRY004
            "archive no_forecast_notes must be an object"
        )
    no_forecast_notes: dict[str, str] = {}
    for raw_match_id, note in raw_notes.items():
        match_id = str(raw_match_id)
        if match_id not in seen_ids:
            raise ValueError(
                f"archive no_forecast_notes references unarchived "
                f"match_id {match_id!r}"
            )
        no_forecast_notes[match_id] = str(note)

    all_columns = list(MATCH_COLUMNS) + list(OPTIONAL_MATCH_COLUMNS)
    if raw_match_rows:
        matches_df = pd.DataFrame(
            raw_match_rows, columns=all_columns
        )
    else:
        matches_df = pd.DataFrame(columns=all_columns)
    matches_df = _coerce_id_columns(
        matches_df, _MATCH_ID_COLUMNS
    )
    maps_df = _coerce_id_columns(pd.DataFrame(map_rows), ("match_id",))
    veto_df = _coerce_id_columns(
        pd.DataFrame(veto_rows), ("match_id",)
    )
    return ResultsArchive(
        source=payload["source"],
        matches_df=matches_df,
        maps_df=maps_df,
        veto_df=veto_df,
        abbreviation_to_id=abbreviation_to_id,
        no_forecast_notes=no_forecast_notes,
    )


def read_archive(path) -> ResultsArchive | None:
    """Read and validate a results archive from disk.

    Args:
        path: The archive file path (path-like).

    Returns:
        The parsed :class:`ResultsArchive`, or ``None`` when the file
        does not exist.

    Raises:
        ValueError: If the file is not valid JSON or fails
            :func:`parse_archive` (``json.JSONDecodeError`` is a
            ``ValueError`` subclass).
        OSError: If the file exists but cannot be read.
        UnicodeDecodeError: If the file is not valid UTF-8.
    """
    path = Path(path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return parse_archive(payload)
