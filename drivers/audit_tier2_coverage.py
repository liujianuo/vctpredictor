"""Player last-team coverage audit for the tier-2 scope (M55b1 D7).

Diagnostic only — no model reads this. For each 2026 Stage 2 debut
team (league teams whose first world appearance is on or after
``--debut-after``) and each live 2027 cold-start / rebuilt roster, the
audit traces every starter's most recent appearance strictly before the
team's debut time (league world tables plus the compact tier-2
artifact) and reports whether that last team is a league team, a
tier-2 team, or unknown.

The output JSON holds, per team: the starters, counts by last-team
source, the aggregate last tier-2 teams with their match counts before
the cutoff, and the team's own tier-2 match count; plus overall
tracing percentages for the backtest and live sets.

Exit codes: ``0`` success; ``2`` unreadable/invalid input.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from drivers import evaluate, tier2_data
from drivers.resolve_identities import build_side_rosters
from utils import asof

logger = logging.getLogger(__name__)

APPEARANCE_COLUMNS = (
    "player_id",
    "team_id",
    "team_name",
    "match_id",
    "date",
    "source",
    "region",
)
LIVE_DECISIONS = ("debut", "new")
SCHEMA_VERSION = 1


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC datetime.

    A seam so tests can pin ``generated_at``.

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


def _as_id(value: Any) -> str | None:
    """Normalise a nullable id value to a non-empty string or None.

    Args:
        value: A scalar id read from a table (string, ``None``, NaN or
            a numeric id).

    Returns:
        The stripped string id, or ``None`` when null or blank.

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


def _as_str(value: Any) -> str:
    """Normalise an optional string value to a plain ``str``.

    Args:
        value: A scalar read from a table.

    Returns:
        The string value, or ``""`` for null/NaN values.

    Raises:
        Nothing.
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def last_appearances(
    appearances: pd.DataFrame,
    player_ids: Sequence[str],
    before: pd.Timestamp,
) -> dict[str, dict[str, Any] | None]:
    """Find each player's latest appearance strictly before a cutoff.

    Args:
        appearances: DataFrame with columns ``player_id``,
            ``team_id``, ``team_name``, ``match_id``, ``date``
            (already parsed to timestamps), ``source``
            (``league`` or ``tier2``) and ``region``.
        player_ids: The player ids to look up (strings).
        before: Exclusive upper bound on the appearance date.

    Returns:
        A dict mapping each requested player id (as ``str``) to its
        latest appearance row as a dict (same keys as
        :data:`APPEARANCE_COLUMNS`), or ``None`` when the player has
        no appearance strictly before ``before``. Ties on ``date`` are
        broken by the lexicographically greatest ``match_id`` (as a
        string).

    Raises:
        KeyError: If ``appearances`` is non-empty and lacks a required
            column.
    """
    out: dict[str, dict[str, Any] | None] = {
        str(player_id): None for player_id in player_ids
    }
    if appearances is None or appearances.empty:
        return out
    for column in APPEARANCE_COLUMNS:
        if column not in appearances.columns:
            raise KeyError(column)
    frame = appearances[
        appearances["date"] < before
    ].copy()
    if frame.empty:
        return out
    frame["player_id"] = frame["player_id"].astype(str)
    frame = frame[frame["player_id"].isin(out)]
    if frame.empty:
        return out
    frame["_match_sort"] = frame["match_id"].astype(str)
    frame = frame.sort_values(
        ["date", "_match_sort"], kind="mergesort"
    )
    for player_id, group in frame.groupby("player_id", sort=False):
        row = group.iloc[-1]
        out[player_id] = {
            column: row[column] for column in APPEARANCE_COLUMNS
        }
    return out


def _parsed_dates(frame: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """Parse a table's non-null date column via ``utils.asof``.

    Args:
        frame: A table with ``match_id`` and ``date`` columns.

    Returns:
        A dict mapping ``match_id`` (as ``str``) to the parsed
        :class:`pandas.Timestamp`; rows with a null date are omitted.

    Raises:
        ValueError: If a non-null date cannot be parsed (propagated
            from :func:`utils.asof.parse_date_column`).
    """
    mask = frame["date"].notna()
    if not bool(mask.any()):
        return {}
    parsed = asof.parse_date_column(frame.loc[mask, "date"])
    ids = frame.loc[mask, "match_id"].astype(str)
    return {
        match_id: timestamp
        for match_id, timestamp in zip(ids.tolist(), parsed.tolist())
    }


def _empty_appearances() -> pd.DataFrame:
    """Build an empty appearances frame with the canonical columns.

    Returns:
        An empty ``DataFrame`` with :data:`APPEARANCE_COLUMNS`.

    Raises:
        Nothing.
    """
    return pd.DataFrame(columns=list(APPEARANCE_COLUMNS))


def league_appearances(
    matches_df: pd.DataFrame, pms_df: pd.DataFrame
) -> pd.DataFrame:
    """Build league player-match appearances from the world tables.

    The side is identified by exact ``team_name`` equality against the
    match's ``team1_name``/``team2_name``; identical side names or a
    team name matching neither side are skipped. Rows are
    de-duplicated to one appearance per player per match per team.

    Args:
        matches_df: The world ``matches`` table.
        pms_df: The world ``player_map_stats`` table.

    Returns:
        A DataFrame with :data:`APPEARANCE_COLUMNS` and
        ``source == "league"``; ``date`` is parsed.

    Raises:
        ValueError: If a world match date cannot be parsed.
    """
    dates = _parsed_dates(matches_df)
    info: dict[str, dict[str, Any]] = {}
    for record in matches_df.to_dict("records"):
        match_id = str(record.get("match_id"))
        info[match_id] = {
            "match_id": match_id,
            "date": dates.get(match_id),
            "region": _as_str(record.get("region")),
            "team1_name": _as_str(record.get("team1_name")),
            "team1_id": _as_id(record.get("team1_id")),
            "team2_name": _as_str(record.get("team2_name")),
            "team2_id": _as_id(record.get("team2_id")),
        }
    rows: list[dict[str, Any]] = []
    for pms in pms_df.to_dict("records"):
        player_id = _as_id(pms.get("player_id"))
        if player_id is None:
            continue
        match_id = str(pms.get("match_id"))
        match = info.get(match_id)
        if match is None or match["date"] is None:
            continue
        if match["team1_name"] == match["team2_name"]:
            continue
        team_name = _as_str(pms.get("team_name"))
        if team_name == match["team1_name"]:
            team_id = match["team1_id"]
        elif team_name == match["team2_name"]:
            team_id = match["team2_id"]
        else:
            continue
        rows.append(
            {
                "player_id": player_id,
                "team_id": team_id,
                "team_name": team_name,
                "match_id": match_id,
                "date": match["date"],
                "source": "league",
                "region": match["region"],
            }
        )
    if not rows:
        return _empty_appearances()
    df = pd.DataFrame(rows, columns=list(APPEARANCE_COLUMNS))
    return df.drop_duplicates(
        subset=["player_id", "match_id", "team_id"], keep="first"
    ).reset_index(drop=True)


def tier2_appearances(
    compact: tier2_data.Tier2Compact,
) -> pd.DataFrame:
    """Build tier-2 player-match appearances from the compact artifact.

    Args:
        compact: The validated compact tier-2 artifact.

    Returns:
        A DataFrame with :data:`APPEARANCE_COLUMNS` and
        ``source == "tier2"``; ``date`` is parsed.

    Raises:
        ValueError: If a compact match date cannot be parsed.
    """
    matches = compact.matches
    dates = _parsed_dates(matches)
    info: dict[str, dict[str, Any]] = {}
    for record in matches.to_dict("records"):
        match_id = str(record.get("match_id"))
        info[match_id] = {
            "match_id": match_id,
            "date": dates.get(match_id),
            "region": _as_str(record.get("region")),
            "team1_name": _as_str(record.get("team1_name")),
            "team1_id": _as_id(record.get("team1_id")),
            "team2_name": _as_str(record.get("team2_name")),
            "team2_id": _as_id(record.get("team2_id")),
        }
    rows: list[dict[str, Any]] = []
    for roster in compact.rosters.to_dict("records"):
        player_id = _as_id(roster.get("player_id"))
        if player_id is None:
            continue
        match_id = str(roster.get("match_id"))
        match = info.get(match_id)
        if match is None or match["date"] is None:
            continue
        team_id = _as_id(roster.get("team_id"))
        if team_id is not None and team_id == match["team1_id"]:
            team_name = match["team1_name"]
        elif team_id is not None and team_id == match["team2_id"]:
            team_name = match["team2_name"]
        else:
            continue
        rows.append(
            {
                "player_id": player_id,
                "team_id": team_id,
                "team_name": team_name,
                "match_id": match_id,
                "date": match["date"],
                "source": "tier2",
                "region": match["region"],
            }
        )
    if not rows:
        return _empty_appearances()
    df = pd.DataFrame(rows, columns=list(APPEARANCE_COLUMNS))
    return df.drop_duplicates(
        subset=["player_id", "match_id", "team_id"], keep="first"
    ).reset_index(drop=True)


def _team_match_index(
    matches_df: pd.DataFrame,
) -> dict[str, list[tuple[pd.Timestamp, str]]]:
    """Index a matches table by team id with parsed dates.

    Args:
        matches_df: A table with ``match_id``, ``date``,
            ``team1_id`` and ``team2_id`` columns.

    Returns:
        A dict mapping team id (``str``) to a list of
        ``(date, match_id)`` pairs for every match that team played.

    Raises:
        ValueError: If a match date cannot be parsed.
    """
    dates = _parsed_dates(matches_df)
    index: dict[str, list[tuple[pd.Timestamp, str]]] = {}
    for record in matches_df.to_dict("records"):
        match_id = str(record.get("match_id"))
        date = dates.get(match_id)
        if date is None:
            continue
        for key in ("team1_id", "team2_id"):
            team_id = _as_id(record.get(key))
            if team_id is None:
                continue
            index.setdefault(team_id, []).append((date, match_id))
    return index


def _count_before(
    entries: list[tuple[pd.Timestamp, str]] | None,
    before: pd.Timestamp,
) -> int:
    """Count distinct matches in an index entry before a cutoff.

    Args:
        entries: The ``(date, match_id)`` list for a team, or None.
        before: Exclusive upper bound on the match date.

    Returns:
        The number of distinct match ids dated strictly before
        ``before``.

    Raises:
        Nothing.
    """
    if not entries:
        return 0
    return len(
        {match_id for date, match_id in entries if date < before}
    )


def find_backtest_teams(
    matches_df: pd.DataFrame,
    pms_df: pd.DataFrame,
    debut_after: pd.Timestamp,
) -> list[dict[str, Any]]:
    """Find league teams whose first world appearance is a debut.

    Args:
        matches_df: The world ``matches`` table.
        pms_df: The world ``player_map_stats`` table.
        debut_after: Inclusive cutoff on the team's first world match
            date.

    Returns:
        A list of team dicts (sorted by first match date, match id,
        team id) with keys ``team_id``, ``team_name``, ``before``
        (:class:`pandas.Timestamp`) and ``starters`` (sorted list of
        the first-map roster player ids, or empty when the roster is
        unresolved).

    Raises:
        ValueError: If a world match date cannot be parsed.
    """
    dates = _parsed_dates(matches_df)
    sides = build_side_rosters(matches_df, pms_df)
    best: dict[str, tuple[Any, dict[str, Any]]] = {}
    for side in sides:
        team_id = _as_id(side.get("team_id"))
        if team_id is None:
            continue
        match_id = str(side.get("match_id"))
        date = dates.get(match_id)
        if date is None:
            continue
        key = (date, match_id, int(side.get("side") or 0))
        current = best.get(team_id)
        if current is None or key < current[0]:
            best[team_id] = (key, side)
    teams: list[dict[str, Any]] = []
    for team_id, (key, side) in best.items():
        date, match_id, side_num = key
        if date < debut_after:
            continue
        roster = side.get("roster")
        starters = (
            sorted(str(p) for p in roster)
            if roster is not None
            else []
        )
        teams.append(
            {
                "team_id": team_id,
                "team_name": _as_str(side.get("team_name")),
                "before": date,
                "starters": starters,
                "_sort": (date, match_id, team_id, side_num),
            }
        )
    teams.sort(key=lambda item: item["_sort"])
    for team in teams:
        del team["_sort"]
    return teams


def load_live_teams(
    path: Path, debut_after: pd.Timestamp
) -> list[dict[str, Any]]:
    """Load the live cold-start/rebuilt teams from a roster artifact.

    Args:
        path: Path to the task-140 ``pre_debut_identities.json``
            artifact.
        debut_after: Unused cutoff kept for signature symmetry; live
            entries are filtered by ``decision`` only.

    Returns:
        A list of live team dicts with keys ``team_id``,
        ``team_name``, ``decision``, ``before`` (:class:`Timestamp`
        from the artifact's ``computed_at``) and ``starters`` (sorted
        roster ids).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the artifact JSON is malformed or
            ``computed_at`` cannot be parsed.
        TypeError: If the JSON structure has the wrong type.
        KeyError: If an included entry has no ``page_id``.
    """
    del debut_after
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("live roster artifact must be a JSON object")
    before = asof.parse_query_date(data["computed_at"])
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise TypeError("live roster artifact has no entries list")
    teams: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("live roster entry must be an object")
        decision = entry.get("decision")
        if decision not in LIVE_DECISIONS:
            continue
        page_id = _as_id(entry["page_id"])
        if page_id is None:
            continue
        roster = entry.get("roster") or []
        starters = sorted(str(player) for player in roster)
        teams.append(
            {
                "team_id": page_id,
                "team_name": _as_str(entry.get("team_name")),
                "decision": str(decision),
                "before": before,
                "starters": starters,
            }
        )
    teams.sort(key=lambda item: item["team_id"])
    return teams


def _appearance_counts(
    appearances: pd.DataFrame, before: pd.Timestamp
) -> dict[tuple[str, str | None], int]:
    """Count distinct matches per (player, team) before a cutoff.

    Args:
        appearances: The combined appearances DataFrame.
        before: Exclusive upper bound on the appearance date.

    Returns:
        A dict mapping ``(player_id, team_id_or_None)`` to the number
        of distinct match ids strictly before ``before``.

    Raises:
        Nothing.
    """
    if appearances.empty:
        return {}
    frame = appearances[appearances["date"] < before]
    if frame.empty:
        return {}
    counts: dict[tuple[str, str | None], set[str]] = {}
    for record in frame.to_dict("records"):
        player_id = str(record["player_id"])
        team_id = _as_id(record["team_id"])
        key = (player_id, team_id)
        counts.setdefault(key, set()).add(str(record["match_id"]))
    return {key: len(value) for key, value in counts.items()}


def _team_report(
    team_id: str,
    team_name: str,
    starters: list[str],
    before: pd.Timestamp,
    appearances: pd.DataFrame,
    tier2_index: dict[str, list[tuple[pd.Timestamp, str]]],
) -> dict[str, Any]:
    """Build the coverage report entry for one team.

    Args:
        team_id: The team's vlr page id.
        team_name: The team's display name.
        starters: The team's starter player ids.
        before: Exclusive cutoff timestamp for last appearances.
        appearances: The combined league + tier-2 appearances.
        tier2_index: The tier-2 team match index.

    Returns:
        A JSON-serialisable dict describing the team's tracing:
        ``team_id``, ``team_name``, ``before``, ``starters``,
        ``source_counts``, ``last_tier2_teams``,
        ``own_page_tier2_matches`` and ``starters_detail``.

    Raises:
        Nothing.
    """
    last = last_appearances(appearances, starters, before)
    counts = _appearance_counts(appearances, before)
    source_counts = {"league": 0, "tier2": 0, "none": 0}
    detail: list[dict[str, Any]] = []
    by_last_tier2: dict[str, dict[str, Any]] = {}
    for player_id in starters:
        row = last.get(str(player_id))
        if row is None:
            source_counts["none"] += 1
            detail.append(
                {
                    "player_id": str(player_id),
                    "source": "none",
                    "team_id": None,
                    "team_name": None,
                    "match_id": None,
                    "date": None,
                    "last_team_matches": 0,
                }
            )
            continue
        source = str(row["source"])
        source_counts[source] += 1
        last_team_id = _as_id(row["team_id"])
        last_team_matches = counts.get(
            (str(player_id), last_team_id), 0
        )
        detail.append(
            {
                "player_id": str(player_id),
                "source": source,
                "team_id": last_team_id,
                "team_name": _as_str(row["team_name"]),
                "match_id": str(row["match_id"]),
                "date": row["date"].isoformat(),
                "last_team_matches": last_team_matches,
            }
        )
        if source == "tier2" and last_team_id is not None:
            bucket = by_last_tier2.setdefault(
                last_team_id,
                {
                    "team_id": last_team_id,
                    "team_name": _as_str(row["team_name"]),
                    "starters": 0,
                },
            )
            bucket["starters"] += 1
    last_tier2_teams = []
    for key in sorted(by_last_tier2):
        bucket = by_last_tier2[key]
        bucket["matches_before"] = _count_before(
            tier2_index.get(key), before
        )
        last_tier2_teams.append(bucket)
    return {
        "team_id": team_id,
        "team_name": team_name,
        "before": before.isoformat(),
        "starters": list(starters),
        "source_counts": source_counts,
        "last_tier2_teams": last_tier2_teams,
        "own_page_tier2_matches": _count_before(
            tier2_index.get(team_id), before
        ),
        "starters_detail": detail,
    }


def _overall(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate tracing percentages over a set of team reports.

    Args:
        reports: The per-team report dicts.

    Returns:
        A dict with ``teams``, ``starters``, ``with_any_last_team``,
        ``pct_any_last_team``, ``with_league_last_team``,
        ``with_tier2_last_team`` and ``pct_tier2_last_team`` (integer
        counts and percentages rounded to 2 decimals, or 0.0 when
        there are no starters).

    Raises:
        Nothing.
    """
    teams = len(reports)
    starters = sum(len(report["starters"]) for report in reports)
    league = sum(
        report["source_counts"]["league"] for report in reports
    )
    tier2 = sum(
        report["source_counts"]["tier2"] for report in reports
    )
    any_last = league + tier2
    if starters:
        pct_any = round(100.0 * any_last / starters, 2)
        pct_tier2 = round(100.0 * tier2 / starters, 2)
    else:
        pct_any = 0.0
        pct_tier2 = 0.0
    return {
        "teams": teams,
        "starters": starters,
        "with_any_last_team": any_last,
        "pct_any_last_team": pct_any,
        "with_league_last_team": league,
        "with_tier2_last_team": tier2,
        "pct_tier2_last_team": pct_tier2,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the audit_tier2_coverage command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``tier2_dir`` (default
        ``data/tier2``), ``league_version`` (default ``world``),
        ``output_dir`` (default ``data``), ``debut_after`` (default
        ``2026-07-01``), ``live_rosters`` (default ``None``) and
        ``out`` (required path).

    Raises:
        SystemExit: On invalid arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Player last-team coverage audit for the tier-2 scope."
        )
    )
    parser.add_argument("--tier2-dir", default="data/tier2")
    parser.add_argument("--league-version", default="world")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--debut-after", default="2026-07-01")
    parser.add_argument("--live-rosters", default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the coverage audit and write its JSON report.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        ``0`` on success; ``2`` if an input table, compact artifact
        or roster file is missing or unreadable/invalid.

    Raises:
        OSError: If the output file cannot be written.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    try:
        debut_after = asof.parse_query_date(args.debut_after)
        matches_df = evaluate.load_matches_table(
            output_dir, args.league_version
        )
        pms_df = evaluate.load_player_map_stats_table(
            output_dir, args.league_version
        )
        compact = tier2_data.load_tier2_compact(Path(args.tier2_dir))
        live_teams: list[dict[str, Any]] = []
        if args.live_rosters is not None:
            live_teams = load_live_teams(
                Path(args.live_rosters), debut_after
            )
        league = league_appearances(matches_df, pms_df)
        tier2 = tier2_appearances(compact)
        appearances = pd.concat(
            [league, tier2], ignore_index=True
        )
        tier2_index = _team_match_index(compact.matches)
        backtest_teams = find_backtest_teams(
            matches_df, pms_df, debut_after
        )
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        logger.error("aborting: unreadable or invalid input (%s)", exc)
        return 2

    backtest_reports = [
        _team_report(
            team["team_id"],
            team["team_name"],
            team["starters"],
            team["before"],
            appearances,
            tier2_index,
        )
        for team in backtest_teams
    ]
    live_reports = []
    for team in live_teams:
        report = _team_report(
            team["team_id"],
            team["team_name"],
            team["starters"],
            team["before"],
            appearances,
            tier2_index,
        )
        report["decision"] = team["decision"]
        live_reports.append(report)
    overall_backtest = _overall(backtest_reports)
    overall_live = (
        _overall(live_reports) if live_reports else None
    )
    result = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _now_iso(),
        "debut_after": debut_after.isoformat(),
        "overall": {
            "backtest": overall_backtest,
            "live": overall_live,
        },
        "backtest": backtest_reports,
        "live": live_reports,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "coverage: backtest teams=%d starters=%d any=%.1f%% "
        "tier2=%.1f%%; live teams=%d starters=%d any=%.1f%% "
        "tier2=%.1f%%",
        overall_backtest["teams"],
        overall_backtest["starters"],
        overall_backtest["pct_any_last_team"],
        overall_backtest["pct_tier2_last_team"],
        len(live_reports),
        (overall_live or {}).get("starters", 0),
        (overall_live or {}).get("pct_any_last_team", 0.0),
        (overall_live or {}).get("pct_tier2_last_team", 0.0),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
