"""Rating-graph connectivity diagnostic driver (roadmap M47.5).

Writes a per-cutoff JSON report combining the M48 hierarchical
``features.elo.region_strength_as_of`` result (offsets, posterior SDs,
shrinkage, effective map counts, region-graph components and the
connectivity gate) with the team-match graph summary from
``features.elo.team_graph_summary`` and the number of completed matches
strictly before each cutoff.

Cutoffs default to ``auto``: every Monday from the Monday on or before
the first completed match date through the Monday after the last, plus
each international event's first match day and the day after each
event's last match day.

Exit codes
----------
- ``0`` on success (a one-line summary is logged).
- Any hard failure raises and propagates (drivers doctrine): missing
  tables, invalid flags, an invalid report path or cutoff, an invalid
  tau, or any downstream feature error.

Report
------
The JSON report is written to
``<output_dir>/<version>/rating_graph_connectivity.json`` unless
``--report-path`` is given (which must not end in ``_model.json``:
this driver writes no model artifacts).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import evaluate
from features import elo
from utils import asof

logger = logging.getLogger(__name__)


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse the diagnose_rating_graph.py command line.

    Args:
        argv: The argument list to parse; ``None`` (default) uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (str, default
        ``"world2026"``), ``output_dir`` (str, default ``"data"``),
        ``cutoffs`` (str, default ``"auto"``), ``tau_all`` (float,
        default ``40.0``), ``tau_season`` (float, default ``30.0``)
        and ``report_path`` (str or ``None``).

    Raises:
        SystemExit: On invalid argparse input (unknown flag,
            non-numeric tau, or ``--report-path`` ending in
            ``_model.json``).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Write the M47.5 rating-graph connectivity diagnostic "
            "JSON report."
        )
    )
    parser.add_argument(
        "--version",
        default="world2026",
        help="input subdirectory name under --output-dir "
        "(default: world2026)",
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help="parent directory the version subdirectory lives under "
        "(default: data)",
    )
    parser.add_argument(
        "--cutoffs",
        default="auto",
        help=(
            "'auto' (default) or a comma-separated list of ISO dates "
            "(YYYY-MM-DD)"
        ),
    )
    parser.add_argument(
        "--tau-all",
        type=float,
        default=elo.REGION_STRENGTH_TAU_ALL,
        help="all-time region prior SD in Elo points (default: 40.0)",
    )
    parser.add_argument(
        "--tau-season",
        type=float,
        default=elo.REGION_STRENGTH_TAU_SEASON,
        help=(
            "region-season deviation prior SD in Elo points "
            "(default: 30.0)"
        ),
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help=(
            "output JSON report path (default: "
            "<output-dir>/<version>/rating_graph_connectivity.json; "
            "must not end in _model.json)"
        ),
    )
    args = parser.parse_args(argv)
    if args.report_path is not None and Path(
        args.report_path
    ).name.endswith("_model.json"):
        parser.error(
            "--report-path must not end in '_model.json' (this "
            "driver writes no model artifacts)"
        )
    return args


def _parse_cutoffs(text: str) -> list[str]:
    """Parse a comma-separated list of ISO cutoff dates.

    Args:
        text: The raw comma-separated date list.

    Returns:
        The stripped date strings in the given order.

    Raises:
        ValueError: If the list is empty, has an empty item, or an
            item is not a valid cutoff date (propagated from
            ``utils.asof.parse_query_date``).
    """
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(part == "" for part in parts):
        raise ValueError(
            "--cutoffs must be 'auto' or a comma-separated date list"
        )
    for part in parts:
        asof.parse_query_date(part)
    return parts


def _load_tables(
    output_dir: Path, version: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the matches and maps tables for one version.

    Uses the same loaders as ``drivers.evaluate_region_splits``.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under.
        version: The dataset version subdirectory name.

    Returns:
        A ``(matches_df, maps_df)`` tuple.

    Raises:
        FileNotFoundError: If either table is missing (propagated).
        ValueError / KeyError: On a stale or malformed identity table
            or a missing table column (propagated).
    """
    matches_df = evaluate.load_feature_matches_table(
        output_dir, version
    )
    maps_df = evaluate.load_maps_table(output_dir, version)
    return matches_df, maps_df


def auto_cutoffs(matches_df: pd.DataFrame) -> list[str]:
    """Build the default diagnostic cutoff list for a matches table.

    Returns the sorted unique ``YYYY-MM-DD`` strings of every Monday
    from the Monday on or before the first completed match date through
    the Monday after the last completed match date, plus each
    international event's first match day and the day after each
    international event's last match day.

    Args:
        matches_df: The materialised ``matches`` table (needs
            ``date``, ``status``, ``event_name`` and optionally
            ``region``).

    Returns:
        A sorted list of unique ISO date strings (empty when there are
        no completed matches).

    Raises:
        KeyError: If a required column is missing.
        ValueError: If a completed match date is null/unparseable/
            timezone-aware (propagated from ``utils.asof``).
    """
    asof.require_columns(
        matches_df,
        (asof.DATE_COL, asof.STATUS_COL, "event_name"),
        "matches_df",
    )
    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    if completed.empty:
        return []
    parsed = asof.parse_date_column(completed[asof.DATE_COL])
    cutoffs: set[str] = set()
    first_date = parsed.min()
    last_date = parsed.max()
    start_monday = first_date - pd.Timedelta(
        days=int(first_date.weekday())
    )
    end_monday = last_date + pd.Timedelta(
        days=7 - int(last_date.weekday())
    )
    current = start_monday
    while current <= end_monday:
        cutoffs.add(current.strftime("%Y-%m-%d"))
        current = current + pd.Timedelta(days=7)
    if "region" in matches_df.columns:
        international = completed[
            completed["region"] == "international"
        ]
        if len(international) > 0:
            intl_dates = asof.parse_date_column(
                international[asof.DATE_COL]
            )
            dates_frame = pd.DataFrame(
                {
                    "event_name": international[
                        "event_name"
                    ].to_numpy(),
                    "parsed_date": intl_dates.to_numpy(),
                }
            )
            for _event, group in dates_frame.groupby(
                "event_name", sort=True
            ):
                first_day = group["parsed_date"].min()
                last_day = group["parsed_date"].max()
                cutoffs.add(pd.Timestamp(first_day).strftime("%Y-%m-%d"))
                cutoffs.add(
                    (
                        pd.Timestamp(last_day)
                        + pd.Timedelta(days=1)
                    ).strftime("%Y-%m-%d")
                )
    return sorted(cutoffs)


def cutoff_block(
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    tau_all: float,
    tau_season: float,
) -> dict:
    """Build one cutoff's combined region-strength and graph diagnostic.

    Combines every field of ``features.elo.region_strength_as_of``
    (with tuples converted to lists for JSON), the
    ``features.elo.team_graph_summary`` dict under ``team_graph``, and
    the count of completed matches dated strictly before ``date``.

    Args:
        date: The ISO cutoff date string.
        matches_df: The materialised ``matches`` table.
        maps_df: The materialised ``maps`` table.
        tau_all: All-time region prior SD in Elo points.
        tau_season: Region-season deviation prior SD in Elo points.

    Returns:
        A JSON-friendly dict for the cutoff.

    Raises:
        ValueError: If ``tau_all``/``tau_season`` or a date is invalid,
            or any feature computation fails (propagated from
            ``features.elo.region_strength_as_of`` /
            ``features.elo.team_graph_summary``).
        KeyError: If a table lacks a required column (propagated).
        TypeError: If the date is list-like (propagated).
    """
    strength = elo.region_strength_as_of(
        date,
        matches_df,
        maps_df,
        tau_all=tau_all,
        tau_season=tau_season,
    )
    graph = elo.team_graph_summary(date, matches_df, maps_df)
    query = asof.parse_query_date(date)
    completed = matches_df[
        matches_df[asof.STATUS_COL] == asof.COMPLETED_STATUS
    ]
    if completed.empty:
        n_before = 0
    else:
        parsed = asof.parse_date_column(completed[asof.DATE_COL])
        n_before = int((parsed < query).sum())
    return {
        "date": strength.date,
        "season": int(strength.season),
        "tau_all": float(strength.tau_all),
        "tau_season": float(strength.tau_season),
        "offsets": dict(strength.offsets),
        "all_time": dict(strength.all_time),
        "season_deviation": dict(strength.season_deviation),
        "posterior_sd": dict(strength.posterior_sd),
        "prior_sd_combined": dict(strength.prior_sd_combined),
        "shrinkage": dict(strength.shrinkage),
        "n_eff": dict(strength.n_eff),
        "n_eff_season": dict(strength.n_eff_season),
        "n_cross_maps": int(strength.n_cross_maps),
        "n_cross_matches": int(strength.n_cross_matches),
        "maps_by_region": dict(strength.maps_by_region),
        "pair_maps_by_season": {
            season: dict(counts)
            for season, counts in strength.pair_maps_by_season.items()
        },
        "pair_matches_by_season": {
            season: dict(counts)
            for season, counts in (
                strength.pair_matches_by_season.items()
            )
        },
        "components": [
            list(component) for component in strength.components
        ],
        "main_component": (
            list(strength.main_component)
            if strength.main_component is not None
            else None
        ),
        "gated_regions": list(strength.gated_regions),
        "is_connected": bool(strength.is_connected),
        "n_iter": int(strength.n_iter),
        "team_graph": graph,
        "n_completed_matches_before": n_before,
    }


def summary_block(blocks: Sequence[Mapping[str, object]]) -> dict:
    """Summarise a sequence of cutoff blocks.

    Args:
        blocks: The cutoff dicts from :func:`cutoff_block`.

    Returns:
        A dict with ``first_connected_cutoff`` (first cutoff date with
        ``is_connected`` and ``n_cross_maps > 0``, or ``None``),
        ``cutoffs_with_gated_regions`` (list of
        ``{"date", "gated_regions"}``), the per-region
        ``min_n_eff_by_region_after_first_connected`` (minimum
        ``n_eff`` across cutoffs at or after the first connected one)
        and the sorted ``regions`` list.

    Raises:
        KeyError: If a block lacks ``date`` (or the numeric fields it
            needs).
    """
    ordered = sorted(blocks, key=lambda block: block["date"])
    regions = sorted(
        {
            region
            for block in ordered
            for region in block.get("offsets", {})
        }
    )
    first_connected: str | None = None
    for block in ordered:
        if block.get("is_connected") and block.get(
            "n_cross_maps", 0
        ) > 0:
            first_connected = str(block["date"])
            break
    gated_list = [
        {
            "date": block["date"],
            "gated_regions": list(block.get("gated_regions", [])),
        }
        for block in ordered
        if block.get("gated_regions")
    ]
    min_n_eff: dict[str, float] = {}
    if first_connected is not None:
        for block in ordered:
            if str(block["date"]) < first_connected:
                continue
            for region, value in block.get("n_eff", {}).items():
                if value is None:
                    continue
                numeric = float(value)
                if (
                    region not in min_n_eff
                    or numeric < min_n_eff[region]
                ):
                    min_n_eff[region] = numeric
    return {
        "first_connected_cutoff": first_connected,
        "cutoffs_with_gated_regions": gated_list,
        "min_n_eff_by_region_after_first_connected": dict(
            sorted(min_n_eff.items())
        ),
        "regions": regions,
    }


def _sanitize_json(value: object) -> object:
    """Convert a report value into strict finite JSON-safe data.

    Recursively converts mappings, lists/tuples, numpy scalars and
    arrays, ``pandas.Timestamp`` values, and replaces any non-finite
    float (NaN/inf) with ``None``.

    Args:
        value: The value to sanitize.

    Returns:
        A plain Python JSON-serializable value (dict/list/str/int/
        float/bool/None).

    Raises:
        Nothing (unknown objects fall back to ``str``).
    """
    if isinstance(value, Mapping):
        return {
            str(key): _sanitize_json(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_sanitize_json(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _sanitize_json(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return float(value)
        return None
    if isinstance(value, (int, str)) or value is None:
        return value
    return str(value)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the connectivity diagnostic end to end and write the report.

    Args:
        argv: The argument list to parse (``None`` means
            ``sys.argv[1:]``).

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If ``--cutoffs`` is invalid, there are no cutoffs
            to evaluate, a tau is invalid, or any feature computation
            fails (propagated).
        KeyError: If a required table column is missing (propagated).
        FileNotFoundError: If an input table is missing (propagated).
        OSError: If the report cannot be written.
        SystemExit: On invalid argparse input (propagated from
            :func:`parse_args`).
    """
    start_time = time.perf_counter()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    if args.report_path is None:
        report_path = (
            output_dir
            / args.version
            / "rating_graph_connectivity.json"
        )
    else:
        report_path = Path(args.report_path)
    matches_df, maps_df = _load_tables(output_dir, args.version)
    if args.cutoffs == "auto":
        cutoffs = auto_cutoffs(matches_df)
    else:
        cutoffs = _parse_cutoffs(args.cutoffs)
    if not cutoffs:
        raise ValueError("no cutoffs to evaluate")
    blocks = [
        cutoff_block(
            cutoff,
            matches_df,
            maps_df,
            args.tau_all,
            args.tau_season,
        )
        for cutoff in cutoffs
    ]
    summary = summary_block(blocks)
    report = {
        "version": args.version,
        "generated_by": "drivers.diagnose_rating_graph",
        "tau_all": float(args.tau_all),
        "tau_season": float(args.tau_season),
        "cutoffs": list(cutoffs),
        "summary": summary,
        "blocks": blocks,
        "runtime": {
            "total_seconds": float(
                time.perf_counter() - start_time
            ),
        },
    }
    safe_report = _sanitize_json(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n"
    )
    logger.info(
        "rating graph diagnostic complete: cutoffs=%d "
        "first_connected=%s report=%s",
        len(cutoffs),
        summary.get("first_connected_cutoff"),
        report_path,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
