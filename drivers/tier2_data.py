"""Compact tier-2 artifact builder and loader (M55b1 D5/D6).

``build`` reads the materialised tier-2 tables produced by
``drivers.materialize --version tier2`` (``matches``, ``maps`` and
``player_map_stats`` under ``<output-dir>/tier2/``) plus the ``tier2``
scope from ``config.json`` and writes the small committed artifact:
``tier2_matches.parquet``, ``tier2_maps.parquet``,
``tier2_rosters.parquet`` and ``tier2_manifest.json``.

``load_tier2_compact`` is the M55c-facing reader: it validates the
manifest, the file hashes, row counts, required columns and match-id
referential integrity before returning a :class:`Tier2Compact`.

CLI exit codes: ``0`` success; ``1`` missing input/manifest file;
``2`` invalid artifact or configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from drivers import evaluate
from utils import config as config_module
from utils.table_io import write_parquet

logger = logging.getLogger(__name__)

SCOPE_NAME = "tier2"
MANIFEST_NAME = "tier2_manifest.json"
MATCHES_FILE = "tier2_matches.parquet"
MAPS_FILE = "tier2_maps.parquet"
ROSTERS_FILE = "tier2_rosters.parquet"
SCHEMA_VERSION = 1
MAX_ARTIFACT_BYTES = 2 * 1024 * 1024

MATCHES_OUT_COLUMNS = (
    "match_id",
    "event_id",
    "event_name",
    "region",
    "date",
    "season",
    "series_stage",
    "best_of",
    "team1_id",
    "team1_name",
    "team2_id",
    "team2_name",
    "team1_score",
    "team2_score",
)
MAPS_OUT_COLUMNS = (
    "match_id",
    "map_index",
    "map_name",
    "team1_score",
    "team2_score",
)
ROSTERS_OUT_COLUMNS = (
    "match_id",
    "team_id",
    "player_id",
    "player_name",
    "maps_played",
    "on_first_map",
)


class Tier2ArtifactError(ValueError):
    """A tier-2 compact artifact or its inputs is invalid."""


@dataclass(frozen=True)
class Tier2Compact:
    """The validated compact tier-2 artifact.

    Attributes:
        matches: The ``tier2_matches`` DataFrame (one row per series).
        maps: The ``tier2_maps`` DataFrame (one row per map).
        rosters: The ``tier2_rosters`` DataFrame (one row per
            match/side/player).
        manifest: The parsed ``tier2_manifest.json`` dict.
    """

    matches: pd.DataFrame
    maps: pd.DataFrame
    rosters: pd.DataFrame
    manifest: dict[str, Any]


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC datetime.

    A seam so tests can pin ``built_at``.

    Returns:
        The current UTC :class:`datetime.datetime`.
    """
    return datetime.now(timezone.utc)  # noqa: UP017


def _now_iso() -> str:
    """Render ``_utcnow()`` as a naive-UTC ISO-8601 string.

    Returns:
        The current UTC time with no timezone suffix.
    """
    return _utcnow().astimezone(timezone.utc).replace(  # noqa: UP017
        tzinfo=None
    ).isoformat()


def _clean_id(value: Any) -> str | None:
    """Normalise a nullable id value to a non-empty string or None.

    Args:
        value: A scalar read from the materialised table (string,
            ``None``, NaN or a numeric id).

    Returns:
        The stripped string form of the id, or ``None`` when the value
        is null, NaN or blank.

    Raises:
        Nothing.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    return text or None


def _clean_str(value: Any) -> str | None:
    """Normalise an optional string table value.

    Args:
        value: A scalar read from the materialised table.

    Returns:
        The string value, or ``None`` for null/NaN/blank values.

    Raises:
        Nothing.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value)
    return text if text.strip() else None


def _int64(series: pd.Series) -> pd.Series:
    """Convert a numeric table column to nullable ``Int64``.

    Args:
        series: The source column (may hold ints, floats or None).

    Returns:
        A ``pandas.Series`` with dtype ``Int64`` (nulls preserved).

    Raises:
        ValueError / TypeError: If a non-null value is not numeric
            (propagated from ``pd.to_numeric``).
    """
    numeric = pd.to_numeric(series, errors="raise")
    return numeric.astype("Int64")


def _build_matches_rows(
    matches_df: pd.DataFrame,
    scope: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Build compact match rows, dropping rows without both team ids.

    Args:
        matches_df: The materialised ``matches`` table.
        scope: The configured ``tier2`` :class:`utils.config.EventScope`.

    Returns:
        A tuple ``(rows, dropped_missing_team_id)`` of compact row
        dicts and the count of rows dropped for a missing team id.

    Raises:
        Tier2ArtifactError: If a kept match's ``event_name`` is not one
            of the configured scope event names.
    """
    meta = {
        event.name: (event.id, event.region) for event in scope.events
    }
    rows: list[dict[str, Any]] = []
    dropped = 0
    for record in matches_df.to_dict("records"):
        team1_id = _clean_id(record.get("team1_id"))
        team2_id = _clean_id(record.get("team2_id"))
        if team1_id is None or team2_id is None:
            dropped += 1
            continue
        event_name = record.get("event_name")
        if event_name not in meta:
            raise Tier2ArtifactError(
                "match "
                f"{record.get('match_id')!r} has event_name "
                f"{event_name!r} outside the tier2 scope"
            )
        event_id, region = meta[event_name]
        season = record.get("season")
        if season is not None:
            try:
                if pd.isna(season):
                    season = None
            except (TypeError, ValueError):
                pass
        rows.append(
            {
                "match_id": str(record.get("match_id")),
                "event_id": int(event_id),
                "event_name": str(event_name),
                "region": region,
                "date": _clean_str(record.get("date")),
                "season": (
                    int(season) if season is not None else None
                ),
                "series_stage": _clean_str(
                    record.get("series_stage")
                ),
                "best_of": _clean_str(record.get("best_of")),
                "team1_id": team1_id,
                "team1_name": str(
                    _clean_str(record.get("team1_name")) or ""
                ),
                "team2_id": team2_id,
                "team2_name": str(
                    _clean_str(record.get("team2_name")) or ""
                ),
                "team1_score": record.get("team1_score"),
                "team2_score": record.get("team2_score"),
            }
        )
    return rows, dropped


def _build_rosters(
    pms_df: pd.DataFrame,
    kept_matches: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Build compact roster rows for every kept match.

    Args:
        pms_df: The materialised ``player_map_stats`` table.
        kept_matches: The kept compact match rows (both team ids set).

    Returns:
        A tuple ``(rows, dropped_roster_rows, dropped_null_player_id)``
        of roster row dicts, the count of player-map rows dropped
        because the match's names are identical or the row's team name
        matches neither side, and the count of valid-side rows dropped
        for a null player id.

    Raises:
        Nothing.
    """
    pms_ids = pms_df["match_id"].astype(str)
    rows: list[dict[str, Any]] = []
    dropped_roster = 0
    dropped_null_player = 0
    for match in kept_matches:
        match_id = match["match_id"]
        match_rows = pms_df[pms_ids == match_id]
        team1_name = match["team1_name"]
        team2_name = match["team2_name"]
        sides = {
            team1_name: match["team1_id"],
            team2_name: match["team2_id"],
        }
        if team1_name == team2_name:
            dropped_roster += len(match_rows)
            continue
        if match_rows.empty:
            continue
        first_map = match_rows["map_index"].min()
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for pms in match_rows.to_dict("records"):
            team_name = pms.get("team_name")
            if team_name not in sides:
                dropped_roster += 1
                continue
            player_id = _clean_id(pms.get("player_id"))
            if player_id is None:
                dropped_null_player += 1
                continue
            team_id = sides[team_name]
            key = (team_id, player_id)
            map_index = int(pms.get("map_index"))
            entry = grouped.get(key)
            if entry is None:
                entry = {
                    "match_id": match_id,
                    "team_id": team_id,
                    "player_id": player_id,
                    "player_name": (
                        _clean_str(pms.get("player_name")) or ""
                    ),
                    "first_seen_map": map_index,
                    "maps": set(),
                    "on_first_map": False,
                }
                grouped[key] = entry
            elif map_index < entry["first_seen_map"]:
                entry["first_seen_map"] = map_index
                entry["player_name"] = (
                    _clean_str(pms.get("player_name")) or ""
                )
            entry["maps"].add(map_index)
            if map_index == first_map:
                entry["on_first_map"] = True
        for entry in grouped.values():
            rows.append(
                {
                    "match_id": entry["match_id"],
                    "team_id": entry["team_id"],
                    "player_id": entry["player_id"],
                    "player_name": entry["player_name"],
                    "maps_played": len(entry["maps"]),
                    "on_first_map": bool(entry["on_first_map"]),
                }
            )
    return rows, dropped_roster, dropped_null_player


def _frame_matches(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the typed ``tier2_matches`` DataFrame.

    Args:
        rows: Compact match row dicts.

    Returns:
        The typed, sorted ``tier2_matches`` DataFrame.

    Raises:
        Nothing (pandas conversion errors would propagate).
    """
    df = pd.DataFrame(rows, columns=MATCHES_OUT_COLUMNS)
    if df.empty:
        df["event_id"] = pd.Series([], dtype="int64")
    else:
        df["event_id"] = df["event_id"].astype("int64")
    df["season"] = _int64(df["season"])
    df["team1_score"] = _int64(df["team1_score"])
    df["team2_score"] = _int64(df["team2_score"])
    df = df.sort_values(
        ["date", "match_id"], kind="mergesort", na_position="last"
    )
    return df.reset_index(drop=True)


def _frame_maps(
    maps_df: pd.DataFrame, kept_match_ids: set[str]
) -> pd.DataFrame:
    """Build the typed ``tier2_maps`` DataFrame for kept matches.

    Args:
        maps_df: The materialised ``maps`` table.
        kept_match_ids: The match ids kept in ``tier2_matches``.

    Returns:
        The typed, sorted ``tier2_maps`` DataFrame.

    Raises:
        Nothing (pandas conversion errors would propagate).
    """
    ids = maps_df["match_id"].astype(str)
    kept = maps_df[ids.isin(kept_match_ids)].copy()
    kept["match_id"] = kept["match_id"].astype(str)
    kept["map_name"] = kept["map_name"].map(_clean_str)
    out = kept[list(MAPS_OUT_COLUMNS)].copy()
    out["map_index"] = _int64(out["map_index"])
    out["team1_score"] = _int64(out["team1_score"])
    out["team2_score"] = _int64(out["team2_score"])
    out = out.sort_values(
        ["match_id", "map_index"], kind="mergesort"
    )
    return out.reset_index(drop=True)


def _frame_rosters(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the typed ``tier2_rosters`` DataFrame.

    Args:
        rows: Compact roster row dicts.

    Returns:
        The typed, sorted ``tier2_rosters`` DataFrame.

    Raises:
        Nothing (pandas conversion errors would propagate).
    """
    df = pd.DataFrame(rows, columns=ROSTERS_OUT_COLUMNS)
    df["maps_played"] = _int64(df["maps_played"])
    df["on_first_map"] = df["on_first_map"].astype(bool)
    df = df.sort_values(
        ["match_id", "team_id", "player_id"], kind="mergesort"
    )
    return df.reset_index(drop=True)


def _file_info(path: Path, rows: int) -> dict[str, Any]:
    """Compute the manifest entry for one parquet file.

    Args:
        path: The written parquet file path.
        rows: The number of data rows written.

    Returns:
        A dict with ``sha256`` (hex digest), ``rows`` and ``bytes``.

    Raises:
        OSError: If the file cannot be read.
    """
    data = path.read_bytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "rows": int(rows),
        "bytes": len(data),
    }


def _load_scrape_block(path: Path) -> dict[str, Any] | None:
    """Load the scrape state + totals block from a progress file.

    Args:
        path: The path to ``scrape_progress.json``.

    Returns:
        A dict with ``state`` plus the progress ``totals`` keys, or
        ``None`` when the progress file does not exist.

    Raises:
        ValueError / OSError: If the progress file exists but cannot be
            read or parsed.
    """
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    block: dict[str, Any] = {"state": data.get("state")}
    totals = data.get("totals")
    if isinstance(totals, dict):
        block.update(totals)
    return block


def build_compact(
    output_dir: Path,
    config=None,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Build the compact tier-2 artifact from the materialised tables.

    Args:
        output_dir: The parent data directory (``<output_dir>/tier2/``
            holds both the materialised tables and the compact files).
        config: An optional loaded :class:`utils.config.Config` (a test
            seam; ``None`` loads the real config).
        progress_path: Optional override for the scrape progress file
            to record in the manifest; defaults to
            ``<output_dir>/tier2/scrape_progress.json``.

    Returns:
        The manifest dict that was written.

    Raises:
        FileNotFoundError: If the materialised tier-2 tables are
            missing (propagated from the table loaders).
        Tier2ArtifactError: If the ``tier2`` scope is missing, a match
            event name is outside the scope, or the written compact
            files exceed the 2 MB size gate.
        OSError / ValueError: If the output files cannot be written.
    """
    if config is None:
        config = config_module.load_config()
    scope = config.event_scopes.get(SCOPE_NAME)
    if scope is None:
        raise Tier2ArtifactError("config has no tier2 event scope")
    output_dir = Path(output_dir)
    out_dir = output_dir / SCOPE_NAME
    matches_df = evaluate.load_matches_table(output_dir, SCOPE_NAME)
    maps_df = evaluate.load_maps_table(output_dir, SCOPE_NAME)
    pms_df = evaluate.load_player_map_stats_table(
        output_dir, SCOPE_NAME
    )

    rows, dropped_missing_team_id = _build_matches_rows(
        matches_df, scope
    )
    matches_out = _frame_matches(rows)
    kept_ids = set(matches_out["match_id"].astype(str))
    maps_out = _frame_maps(maps_df, kept_ids)
    roster_rows, dropped_roster, dropped_null_player = _build_rosters(
        pms_df, matches_out.to_dict("records")
    )
    rosters_out = _frame_rosters(roster_rows)

    paths = {
        MATCHES_FILE: matches_out,
        MAPS_FILE: maps_out,
        ROSTERS_FILE: rosters_out,
    }
    files_block: dict[str, Any] = {}
    for filename, frame in paths.items():
        path = out_dir / filename
        write_parquet(frame, path)
        files_block[filename] = _file_info(path, len(frame))
    total_bytes = sum(info["bytes"] for info in files_block.values())
    if total_bytes > MAX_ARTIFACT_BYTES:
        raise Tier2ArtifactError(
            f"compact artifact is {total_bytes} bytes, over the "
            f"{MAX_ARTIFACT_BYTES}-byte size gate; not committing"
        )

    team_ids = set(matches_out["team1_id"]) | set(
        matches_out["team2_id"]
    )
    player_ids = set(rosters_out["player_id"])
    dates = [
        value
        for value in matches_out["date"].tolist()
        if isinstance(value, str)
    ]
    events_block: list[dict[str, Any]] = []
    for event in scope.events:
        subset = matches_out[matches_out["event_name"] == event.name]
        event_dates = [
            value
            for value in subset["date"].tolist()
            if isinstance(value, str)
        ]
        events_block.append(
            {
                "id": event.id,
                "name": event.name,
                "region": event.region,
                "matches": len(subset),
                "first_date": (
                    min(event_dates) if event_dates else None
                ),
                "last_date": (
                    max(event_dates) if event_dates else None
                ),
            }
        )
    scrape_file = (
        progress_path
        if progress_path is not None
        else out_dir / "scrape_progress.json"
    )
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scope": SCOPE_NAME,
        "built_at": _now_iso(),
        "window": {
            "min_date": min(dates) if dates else None,
            "max_date": max(dates) if dates else None,
        },
        "counts": {
            "events": len(scope.events),
            "matches": len(matches_out),
            "maps": len(maps_out),
            "roster_rows": len(rosters_out),
            "teams": len(team_ids),
            "players": len(player_ids),
            "dropped_missing_team_id": int(dropped_missing_team_id),
            "dropped_roster_rows": int(dropped_roster),
            "dropped_null_player_id": int(dropped_null_player),
        },
        "events": events_block,
        "files": files_block,
        "scrape": _load_scrape_block(scrape_file),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _read_parquet_checked(
    directory: Path, filename: str, entry: Any
) -> pd.DataFrame:
    """Read and hash-check one compact parquet file.

    Args:
        directory: The tier-2 artifact directory.
        filename: The parquet file name.
        entry: The manifest ``files[filename]`` entry.

    Returns:
        The loaded DataFrame.

    Raises:
        Tier2ArtifactError: If the file is missing, unreadable, or its
            sha256 or row count disagrees with the manifest entry.
    """
    if not isinstance(entry, dict):
        raise Tier2ArtifactError(
            f"manifest files[{filename!r}] is not an object"
        )
    path = directory / filename
    if not path.exists():
        raise Tier2ArtifactError(f"missing artifact file {path}")
    data = path.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    expected_sha = entry.get("sha256")
    if expected_sha != actual_sha:
        raise Tier2ArtifactError(
            f"{filename}: sha256 mismatch (manifest {expected_sha!r}, "
            f"actual {actual_sha!r})"
        )
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise Tier2ArtifactError(
            f"{filename}: unreadable parquet ({exc})"
        ) from exc
    expected_rows = entry.get("rows")
    if expected_rows != len(frame):
        raise Tier2ArtifactError(
            f"{filename}: row count mismatch (manifest "
            f"{expected_rows!r}, actual {len(frame)})"
        )
    return frame


def _require_columns(
    frame: pd.DataFrame, columns: Sequence[str], filename: str
) -> None:
    """Validate that a loaded frame has every required column.

    Args:
        frame: The loaded DataFrame.
        columns: The required column names.
        filename: The file name for the error message.

    Returns:
        Nothing.

    Raises:
        Tier2ArtifactError: If any required column is absent.
    """
    missing = [
        column for column in columns if column not in frame.columns
    ]
    if missing:
        raise Tier2ArtifactError(
            f"{filename}: missing required column(s) {missing}"
        )


def load_tier2_compact(directory: Path) -> Tier2Compact:
    """Load and validate the compact tier-2 artifact.

    Args:
        directory: The directory holding ``tier2_manifest.json`` and
            the three ``tier2_*.parquet`` files.

    Returns:
        A :class:`Tier2Compact` with the validated frames and manifest.

    Raises:
        FileNotFoundError: If ``tier2_manifest.json`` does not exist.
        Tier2ArtifactError: If the manifest is malformed or has the
            wrong ``schema_version``/``scope``, a parquet file is
            missing/unreadable, a sha256 or row count disagrees, a
            required column is missing, or maps/rosters carry a
            ``match_id`` absent from ``tier2_matches``.
    """
    directory = Path(directory)
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} is missing")
    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    except (ValueError, OSError) as exc:
        raise Tier2ArtifactError(
            f"{manifest_path}: unreadable manifest ({exc})"
        ) from exc
    if not isinstance(manifest, dict):
        raise Tier2ArtifactError("manifest must be a JSON object")
    version = manifest.get("schema_version")
    if isinstance(version, bool) or version != SCHEMA_VERSION:
        raise Tier2ArtifactError(
            "manifest schema_version must be "
            f"{SCHEMA_VERSION}, got {version!r}"
        )
    if manifest.get("scope") != SCOPE_NAME:
        raise Tier2ArtifactError(
            "manifest scope must be "
            f"{SCOPE_NAME!r}, got {manifest.get('scope')!r}"
        )
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise Tier2ArtifactError("manifest files block is missing")
    matches = _read_parquet_checked(
        directory, MATCHES_FILE, files.get(MATCHES_FILE)
    )
    maps = _read_parquet_checked(
        directory, MAPS_FILE, files.get(MAPS_FILE)
    )
    rosters = _read_parquet_checked(
        directory, ROSTERS_FILE, files.get(ROSTERS_FILE)
    )
    _require_columns(matches, MATCHES_OUT_COLUMNS, MATCHES_FILE)
    _require_columns(maps, MAPS_OUT_COLUMNS, MAPS_FILE)
    _require_columns(rosters, ROSTERS_OUT_COLUMNS, ROSTERS_FILE)
    match_ids = set(matches["match_id"].astype(str))
    for filename, frame in (
        (MAPS_FILE, maps),
        (ROSTERS_FILE, rosters),
    ):
        orphans = set(frame["match_id"].astype(str)) - match_ids
        if orphans:
            raise Tier2ArtifactError(
                f"{filename}: {len(orphans)} orphan match_id(s) not "
                "in tier2_matches"
            )
    return Tier2Compact(
        matches=matches,
        maps=maps,
        rosters=rosters,
        manifest=manifest,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the tier2_data command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``command`` (``build`` or
        ``verify``) and ``output_dir`` (str, default ``"data"``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behaviour).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build or verify the compact tier-2 artifact (M55b1)."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "verify"):
        child = sub.add_parser(command)
        child.add_argument("--output-dir", default="data")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, config=None) -> int:
    """Run the ``build`` or ``verify`` subcommand.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.
        config: Optional loaded :class:`utils.config.Config` for
            ``build`` (a test seam; ``None`` loads the real config).

    Returns:
        ``0`` on success, ``1`` if an input/manifest file is missing,
        ``2`` if the artifact or config is invalid.

    Raises:
        OSError: If a progress or manifest file write fails in a way
            not converted to an exit code.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    directory = output_dir / SCOPE_NAME
    if args.command == "build":
        try:
            manifest = build_compact(
                output_dir, config=config
            )
        except FileNotFoundError as exc:
            logger.error("missing input table: %s", exc)
            return 1
        except Tier2ArtifactError as exc:
            logger.error("build failed: %s", exc)
            return 2
        counts = manifest["counts"]
        logger.info(
            "built tier2 compact artifact: %d matches, %d maps, "
            "%d roster rows, %d teams, %d players",
            counts["matches"],
            counts["maps"],
            counts["roster_rows"],
            counts["teams"],
            counts["players"],
        )
        return 0
    try:
        compact = load_tier2_compact(directory)
    except FileNotFoundError as exc:
        logger.error("missing manifest: %s", exc)
        return 1
    except Tier2ArtifactError as exc:
        logger.error("invalid tier2 artifact: %s", exc)
        return 2
    logger.info(
        "tier2 artifact ok: %d matches, %d maps, %d roster rows",
        len(compact.matches),
        len(compact.maps),
        len(compact.rosters),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
