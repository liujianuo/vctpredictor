"""Derive map-pool runs from scraped veto data (roadmap M43c D4).

The 2024/25 competitive map pools and their rotation dates are not
known from a verifiable public source (Liquipedia refused the
automated fetch with HTTP 403, and the plan forbids guessing). Instead
of writing eras from memory, this evidence tool reads a materialised
dataset's ``matches`` and ``veto_actions`` tables and derives, from the
vetoes themselves, the consecutive runs of matches that vetoed the
same 7-map pool.

A standard Bo3/Bo5 veto names every pool map exactly once (the four
bans, the two picks and the forced decider), so the union of a
match's ban/pick/decider map names is exactly its pool. Grouping
consecutive matches (ordered by date, then match id) with an identical
7-map set therefore recovers the pool rotations as runs. The output is
evidence for a human to turn into ``config.json`` eras in M43c2 — this
tool never writes ``config.json`` itself.

Exit codes:

- ``0`` — at least one run (a complete 7-map veto) was found and the
  JSON was written.
- ``1`` — input error: a table is missing, a required column is
  missing, or the matches table has zero rows.
- ``2`` — the input loaded but no match has a complete 7-map veto, so
  no run can be derived.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from utils import asof
from utils.config import normalize_map_name
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The number of maps a complete standard veto names (4 bans + 2 picks
# + 1 forced decider). A run is only ever formed from a complete set.
POOL_SIZE = 7

# Cap on the per-run ``match_ids_head`` list so the JSON stays bounded
# for a long season; it is evidence, not an exhaustive index.
MATCH_IDS_HEAD_CAP = 5


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the derive_map_pools.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]`` (argparse's standard behavior).

    Returns:
        An ``argparse.Namespace`` with two attributes: ``version``
        (``str``, the dataset subdirectory name, default ``"v1"``) and
        ``output_dir`` (``str``, the parent directory containing the
        version subdirectory, default ``"data"``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Derive consecutive map-pool runs from a materialised "
            "dataset's veto_actions, writing evidence JSON (never "
            "config.json)."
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
        help="parent directory the version subdirectory is under (default: data)",
    )
    return parser.parse_args(argv)


def _read_table(output_dir: Path, version: str, name: str) -> pd.DataFrame:
    """Read one Parquet table and verify its required columns.

    Args:
        output_dir: The parent directory holding the version
            subdirectory.
        version: The version subdirectory name.
        name: The table basename (``"matches"`` or ``"veto_actions"``).

    Returns:
        The loaded ``pandas.DataFrame``.

    Raises:
        FileNotFoundError: If ``<output_dir>/<version>/<name>.parquet``
            does not exist (propagated from ``pandas.read_parquet``).
        KeyError: If a required column is absent from the table.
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


def build_match_pools(
    matches_df: pd.DataFrame, veto_df: pd.DataFrame
) -> tuple[list[dict], list[dict]]:
    """Compute each match's vetoed map set and the incomplete flags.

    Pure function over the two tables: joins veto rows onto matches,
    normalises every map name, and classifies each match's set as
    complete (exactly :data:`POOL_SIZE` distinct maps) or incomplete
    (zero veto rows, a set of a different size, or a missing date).

    Args:
        matches_df: The ``matches`` table (columns ``match_id`` and
            ``date``). Dates are parsed via ``utils.asof``; a null or
            unparseable date flags that match as incomplete rather
            than aborting the whole run.
        veto_df: The ``veto_actions`` table (columns ``match_id`` and
            ``map_name``); ``action`` is not needed — the union of a
            standard veto's ban/pick/decider map names is the pool.

    Returns:
        A tuple of ``(entries, flags)``. ``entries`` is the list of
        complete-veto matches ordered by ``(parsed date, match_id)``,
        each a dict with keys ``match_id``, ``date`` (the raw string),
        ``parsed`` (a ``pandas.Timestamp``) and ``pool`` (a sorted
        tuple of normalised map names). ``flags`` is the list of
        ``incomplete_veto`` flag dicts, each with ``type``,
        ``match_id``, ``date``, ``map_count`` and ``reason``.

    Raises:
        Nothing (null/unparseable dates are flagged, not raised).
    """
    raw_dates = matches_df["date"]
    null_dates = raw_dates.isna()
    if null_dates.any():
        parsed = asof.parse_date_column(raw_dates[~null_dates])
    else:
        parsed = asof.parse_date_column(raw_dates)
    # parsed is aligned to the non-null rows when any null existed;
    # rebuild a full-length alignment by index.
    parsed_full = parsed.reindex(raw_dates.index)

    # match_id -> raw date string, for flag records.
    date_by_id: dict[str, str] = {}
    for match_id, date_val in zip(matches_df["match_id"], raw_dates):
        date_by_id[str(match_id)] = (
            None if pd.isna(date_val) else str(date_val)
        )

    # Build the normalised map set per match from veto rows.
    sets: dict[str, set[str]] = {}
    for match_id, map_name in zip(veto_df["match_id"], veto_df["map_name"]):
        if pd.isna(map_name):
            continue
        sets.setdefault(str(match_id), set()).add(
            normalize_map_name(str(map_name))
        )

    entries: list[dict] = []
    flags: list[dict] = []
    for idx, match_id in enumerate(matches_df["match_id"]):
        match_id = str(match_id)
        pool_set = sets.get(match_id, set())
        date_str = date_by_id[match_id]
        if null_dates.iloc[idx] is True or date_str is None:
            flags.append(
                {
                    "type": "incomplete_veto",
                    "match_id": match_id,
                    "date": date_str,
                    "map_count": len(pool_set),
                    "reason": "missing_date",
                }
            )
            continue
        if len(pool_set) != POOL_SIZE:
            flags.append(
                {
                    "type": "incomplete_veto",
                    "match_id": match_id,
                    "date": date_str,
                    "map_count": len(pool_set),
                    "reason": "no_veto" if not pool_set else "wrong_pool_size",
                }
            )
            continue
        entries.append(
            {
                "match_id": match_id,
                "date": date_str,
                "parsed": parsed_full.iloc[idx],
                "pool": tuple(sorted(pool_set)),
            }
        )

    entries.sort(key=lambda e: (e["parsed"], e["match_id"]))
    return entries, flags


def group_runs(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Group consecutive complete-veto matches into pool runs.

    Two matches belong to the same run when they are adjacent in the
    ``(date, match_id)`` order and share the identical 7-map pool. A
    single-match run sandwiched between two runs of the same other pool
    is flagged as a ``pool_flip`` (usually a data error or a showmatch,
    not a real rotation).

    Args:
        entries: The ordered complete-veto match list returned by
            :func:`build_match_pools` (already sorted).

    Returns:
        A tuple of ``(runs, pool_flip_flags)``. Each run is a dict with
        ``pool`` (list), ``first_date``, ``last_date``, ``n_matches``
        and ``match_ids_head`` (list, capped at
        :data:`MATCH_IDS_HEAD_CAP`). ``pool_flip_flags`` is the list of
        ``pool_flip`` flag dicts (``type``, ``match_id``, ``date``).

    Raises:
        Nothing.
    """
    runs: list[dict] = []
    for entry in entries:
        pool_key = entry["pool"]
        if runs and runs[-1]["_pool_key"] == pool_key:
            run = runs[-1]
            run["n_matches"] += 1
            run["last_date"] = entry["date"]
            if len(run["match_ids_head"]) < MATCH_IDS_HEAD_CAP:
                run["match_ids_head"].append(entry["match_id"])
        else:
            runs.append(
                {
                    "_pool_key": pool_key,
                    "pool": list(pool_key),
                    "first_date": entry["date"],
                    "last_date": entry["date"],
                    "n_matches": 1,
                    "match_ids_head": [entry["match_id"]],
                }
            )

    flags: list[dict] = []
    for i in range(1, len(runs) - 1):
        if (
            runs[i]["n_matches"] == 1
            and runs[i - 1]["_pool_key"] == runs[i + 1]["_pool_key"]
        ):
            flags.append(
                {
                    "type": "pool_flip",
                    "match_id": runs[i]["match_ids_head"][0],
                    "date": runs[i]["first_date"],
                }
            )

    # Drop the internal grouping key before serialising.
    for run in runs:
        run.pop("_pool_key", None)
    return runs, flags


def write_output(
    runs: list[dict],
    flags: list[dict],
    output_dir: Path,
    version: str,
) -> Path:
    """Write the map-pool-runs evidence JSON.

    Args:
        runs: The run list from :func:`group_runs`.
        flags: The flag list (incomplete_veto + pool_flip).
        output_dir: The parent directory holding the version
            subdirectory.
        version: The version subdirectory name.

    Returns:
        The path written (``<output_dir>/<version>/map_pool_runs.json``).

    Raises:
        OSError: If the directory cannot be created or the file cannot
            be written.
    """
    out_dir = output_dir / version
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "map_pool_runs.json"
    payload = {
        "schema_version": 1,
        "runs": runs,
        "flags": flags,
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the map-pool derivation end to end.

    Loads the two tables, computes each match's vetoed pool set,
    groups consecutive identical pools into runs, writes the evidence
    JSON, and prints a human summary (one line per run plus a flags
    count).

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` when at least one run was derived; ``1`` on input error
        (missing table or column, zero matches); ``2`` when the input
        loaded but no match has a complete 7-map veto.

    Raises:
        Nothing; every expected failure mode is converted to an exit
            code. Programming errors (e.g. an unexpected table shape)
            propagate as normal exceptions.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    try:
        matches_df = _read_table(output_dir, args.version, "matches")
        veto_df = _read_table(output_dir, args.version, "veto_actions")
    except (FileNotFoundError, KeyError) as exc:
        logger.error("input error: %s", exc)
        return 1

    if len(matches_df) == 0:
        logger.error("zero matches in %s/%s; nothing to derive", output_dir, args.version)
        return 1

    entries, incomplete_flags = build_match_pools(matches_df, veto_df)
    if not entries:
        logger.error(
            "no match has a complete %d-map veto; cannot derive any run",
            POOL_SIZE,
        )
        return 2

    runs, pool_flip_flags = group_runs(entries)
    flags = incomplete_flags + pool_flip_flags
    path = write_output(runs, flags, output_dir, args.version)

    logger.info("wrote %s", path)
    for run in runs:
        logger.info(
            "run %s..%s (%d match(es)): %s",
            run["first_date"],
            run["last_date"],
            run["n_matches"],
            ", ".join(run["pool"]),
        )
    logger.info("%d flag(s)", len(flags))
    return 0


if __name__ == "__main__":
    sys.exit(main())
