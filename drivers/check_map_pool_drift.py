"""Soft map-pool drift check (roadmap P37, decision D6).

Compares each complete-veto match dated on or after the active era's
start against the map pool configured for the era that date resolves
to. A mismatch means ``config.json`` has no era for a pool rotation
that the scraped vetoes reveal (e.g. a 2027 season pool change), which
would mis-rank predictions that rely on the era pool. This check is
deliberately soft: it never edits ``config.json`` and always exits 0
when the input tables exist, surfacing the drift through WARNING logs
and an optional step-summary line for the human who owns the 2027 era
edit (decision U8).

Reuses :func:`drivers.derive_map_pools.build_match_pools`, so a match's
pool is the union of its standard 7-map veto actions (normalised) and
incomplete vetoes are ignored.

Exit codes:

- ``0`` — the tables loaded (whether or not any drift was found).
- ``2`` — an input table is missing or lacks a required column, the
  config cannot be loaded, or ``ignore_through`` is not a valid date;
  nothing was checked.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from drivers.derive_map_pools import build_match_pools
from utils import asof
from utils import config as config_module
from utils.config import normalize_map_name
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# How many drifting match ids the WARNING log lists.
MATCH_IDS_LOG_CAP = 5


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the check_map_pool_drift.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (dataset
        subdirectory, default ``"v1"``), ``output_dir`` (parent
        directory, default ``"data"``), ``automation`` (path to
        ``automation.json``, default ``"automation.json"``) and
        ``summary`` (path of a markdown summary file to append to,
        defaulting to the ``GITHUB_STEP_SUMMARY`` environment variable
        or ``None``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behaviour).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Soft check for map-pool drift: flag complete-veto matches "
            "whose pool differs from the configured era pool."
        )
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="dataset subdirectory under --output-dir (default: v1)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "parent directory the version subdirectory is under "
            "(default: data)"
        ),
    )
    parser.add_argument(
        "--automation",
        default="automation.json",
        help=(
            "automation config JSON supplying map_pool_drift."
            "ignore_through (default: automation.json; missing file or "
            "section means no ignore)"
        ),
    )
    parser.add_argument(
        "--summary",
        default=os.environ.get("GITHUB_STEP_SUMMARY"),
        help=(
            "file to append a one-line summary to (default: "
            "$GITHUB_STEP_SUMMARY when set)"
        ),
    )
    return parser.parse_args(argv)


def _load_ignore_through(path: str):
    """Load the optional ``map_pool_drift.ignore_through`` date.

    Args:
        path: Path to the automation config JSON.

    Returns:
        The parsed cutoff as a :class:`datetime.date`, or ``None`` when
        the file is missing, lacks the ``map_pool_drift`` section, or
        the section lacks ``ignore_through``.

    Raises:
        ValueError: If the file is unreadable or invalid JSON, the
            section is not an object, or ``ignore_through`` is not a
            valid naive ISO-8601 date (propagated from
            :func:`utils.asof.parse_query_date` or raised locally).
    TypeError: If the parsed root is not a JSON object.
    """
    config_path = Path(path)
    if not config_path.is_file():
        return None
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise TypeError(
            f"{config_path} root must be an object, got "
            f"{type(raw).__name__}"
        )
    section = raw.get("map_pool_drift")
    if section is None:
        return None
    if not isinstance(section, dict):
        raise TypeError(
            f"{config_path}: 'map_pool_drift' must be an object"
        )
    if "ignore_through" not in section:
        return None
    value = section["ignore_through"]
    if not isinstance(value, str) or not value:
        raise ValueError(
            "map_pool_drift.ignore_through must be a non-empty date "
            f"string, got {value!r}"
        )
    return asof.parse_query_date(value).date()


def _read_table(output_dir: Path, version: str, name: str) -> pd.DataFrame:
    """Read one Parquet table and verify its required columns.

    Args:
        output_dir: Parent directory holding the version subdirectory.
        version: The version subdirectory name.
        name: Table basename (``"matches"`` or ``"veto_actions"``).

    Returns:
        The loaded :class:`pandas.DataFrame`.

    Raises:
        FileNotFoundError: If the table file does not exist.
        KeyError: If a required column is absent.
    """
    path = output_dir / version / f"{name}.parquet"
    df = pd.read_parquet(path)
    required = (
        ("match_id", "date")
        if name == "matches"
        else ("match_id", "map_name")
    )
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(
            f"{name} is missing required column(s): {missing}"
        )
    return df


def find_pool_drift(
    matches_df: pd.DataFrame,
    veto_df: pd.DataFrame,
    cfg: config_module.Config,
) -> list[dict]:
    """Find complete-veto matches whose pool differs from their era pool.

    Pure core over the two materialised tables. It reuses
    :func:`drivers.derive_map_pools.build_match_pools` to obtain each
    complete-veto match's normalised 7-map pool, skips matches dated
    before ``cfg.active_era.start`` (historical eras are trusted as
    already configured), resolves each remaining match's date to its
    configured era with :func:`utils.config.Config.era_as_of`, and
    compares the normalised pools.

    Args:
        matches_df: The ``matches`` table (``match_id``, ``date``).
        veto_df: The ``veto_actions`` table (``match_id``, ``map_name``).
        cfg: The validated project config supplying the eras.

    Returns:
        A list of drift dicts, one per drifting match, in
        ``build_match_pools`` order, each with keys ``match_id``
        (``str``), ``date`` (raw date string), ``pool`` (list of
        normalised match-veto map names), ``era`` (the resolved era
        name) and ``era_pool`` (sorted list of normalised configured
        era map names).

    Raises:
        ConfigError: If a map name in either side cannot be normalised
            (propagated from :func:`utils.config.normalize_map_name`).
        ValueError: If the resolved date cannot be passed to
            ``era_as_of`` (should not happen because
            ``build_match_pools`` only returns parseable dates).
    """
    entries, _flags = build_match_pools(matches_df, veto_df)
    active_start = cfg.active_era.start
    drift: list[dict] = []
    for entry in entries:
        match_date = entry["parsed"].date()
        if match_date < active_start:
            continue
        era = cfg.era_as_of(match_date)
        pool = [normalize_map_name(name) for name in entry["pool"]]
        era_pool = sorted(
            {normalize_map_name(name) for name in era.map_pool}
        )
        if set(pool) != set(era_pool):
            drift.append(
                {
                    "match_id": entry["match_id"],
                    "date": entry["date"],
                    "pool": pool,
                    "era": era.name,
                    "era_pool": era_pool,
                }
            )
    return drift


def main(
    argv: Sequence[str] | None = None,
    config: config_module.Config | None = None,
) -> int:
    """Run the soft map-pool drift check end to end.

    Loads the version's ``matches`` and ``veto_actions`` tables, runs
    :func:`find_pool_drift`, splits its matches into known (dated on or
    before ``--automation``'s ``map_pool_drift.ignore_through``) and
    unignored, logs the unignored count and up to
    :data:`MATCH_IDS_LOG_CAP` ids at WARNING when any remain (INFO
    when clean), appends a one-line summary to ``--summary`` (or
    ``$GITHUB_STEP_SUMMARY``) when a summary path is configured, and
    appends ``drift_count=N`` to ``$GITHUB_OUTPUT`` when that variable
    is set (N counts unignored matches only).

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.
        config: Optional validated config seam; ``None`` loads the real
            ``config.json`` via :func:`utils.config.load_config`.

    Returns:
        ``0`` when the tables loaded (even with drift); ``2`` when an
        input table is missing/lacks a required column, the config
        cannot be loaded, or ``ignore_through`` is invalid.

    Raises:
        Nothing; expected input/config failures return ``2``.
        Programming errors propagate as normal exceptions.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if config is None:
        try:
            config = config_module.load_config()
        except config_module.ConfigError as exc:
            logger.error("input error: %s", exc)
            return 2
    try:
        ignore_through = _load_ignore_through(args.automation)
    except (OSError, ValueError, TypeError) as exc:
        logger.error("input error: invalid --automation config: %s", exc)
        return 2
    output_dir = Path(args.output_dir)
    try:
        matches_df = _read_table(
            output_dir, args.version, "matches"
        )
        veto_df = _read_table(
            output_dir, args.version, "veto_actions"
        )
    except (FileNotFoundError, KeyError) as exc:
        logger.error("input error: %s", exc)
        return 2

    drift = find_pool_drift(matches_df, veto_df, config)
    known = []
    unignored = []
    for item in drift:
        if ignore_through is not None:
            item_date = asof.parse_query_date(str(item["date"])).date()
            if item_date <= ignore_through:
                known.append(item)
                continue
        unignored.append(item)
    count = len(unignored)
    if count:
        shown = ", ".join(
            item["match_id"] for item in unignored[:MATCH_IDS_LOG_CAP]
        )
        logger.warning(
            "map-pool drift: %d match(es) use a pool differing from the "
            "configured era pool (first ids: %s)",
            count,
            shown,
        )
    else:
        logger.info("map-pool drift: 0 matches")
    summary_line = f"map-pool drift: {count} match(es)"
    if ignore_through is not None:
        summary_line += (
            f" ({len(known)} known through "
            f"{ignore_through.isoformat()} ignored)"
        )
    if count:
        summary_line += " (" + ", ".join(
            item["match_id"] for item in unignored[:MATCH_IDS_LOG_CAP]
        ) + ")"
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("a", encoding="utf-8") as handle:
            handle.write(summary_line + "\n")
    else:
        logger.info("%s", summary_line)
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        out_path = Path(github_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write(f"drift_count={count}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
