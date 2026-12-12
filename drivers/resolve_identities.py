"""M43b team identity resolver (the standing three-player rule).

Assigns every match side a ``team_identity_id`` from its players'
vlr.gg ids, deterministically, so the features M43d re-keys on can be
built on a stable identity rather than a mutable team id/name.

The rule (roadmap "Standing definition — team identity continuity"):

- A side's roster is its five distinct non-null ``player_id``s on that
  match's first finished map.
- A side continues an existing identity when its roster shares three or
  more ids with that identity's last roster, **regardless of team id or
  name**; zero candidates founds a new identity, and two or more
  candidates continues the one seen most recently (a tie on recency
  makes the side unresolved). After both sides of a match, if both claim
  the same identity they are both unresolved.

This is a **standalone driver, deliberately not wired into materialise
or the pipeline yet** (M43d does that): CI's long-lived scrape cache
predates M43a and its parsed matches have null ``player_id``, so a loud
materialise-time failure would break the weekly refresh before anyone
runs the backfill. Nothing consumes ``team_identity_id`` until M43d.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from utils import asof
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

_MATCHES_COLUMNS = (
    "match_id",
    "date",
    "team1_name",
    "team1_id",
    "team2_name",
    "team2_id",
)
_PMS_COLUMNS = ("match_id", "map_index", "player_id", "team_name")

_TABLE_FILENAME = "team_identities.parquet"
_REPORT_FILENAME = "identity_transitions.json"
_TABLE_COLUMNS = (
    "match_id",
    "side",
    "team_id",
    "team_name",
    "team_identity_id",
    "decision",
    "retained",
)

# Fixed unresolved reasons (D2/D3).
_R_INCOMPLETE = "incomplete_roster"
_R_INDISTINGUISHABLE = "indistinguishable_sides"
_R_MULTIPLE = "multiple_predecessors"
_R_BOTH_SAME = "both_sides_same_identity"
_R_SOURCE = "override_source_unresolved"

# The retention threshold (D3): "three or more".
_MIN_RETAINED = 3


class OverridesError(Exception):
    """The overrides file is structurally invalid (exit 2)."""


@dataclass
class _Identity:
    """One running identity during resolution."""

    identity_id: str
    last_roster: frozenset[str]
    last_match_id: str
    last_team_id: str | None
    last_team_name: str
    last_seq: int


def build_side_rosters(
    matches_df: pd.DataFrame, pms_df: pd.DataFrame
) -> list[dict[str, Any]]:
    """Build one side record per match side with its first-map roster.

    Iterates ``matches_df`` in its given row order, emitting side 1 then
    side 2 per match. A side's roster is the set of distinct non-null
    ``player_id`` values on that match's lowest ``map_index`` that has
    player rows, where ``team_name`` equals the side's ``teamN_name``.
    An incomplete roster (anything other than exactly five distinct
    non-null ids) or identical side names produces an unresolved record
    with a fixed reason and a detail string.

    Args:
        matches_df: The ``matches`` table (columns per
            :data:`_MATCHES_COLUMNS`).
        pms_df: The ``player_map_stats`` table (columns per
            :data:`_PMS_COLUMNS`).

    Returns:
        A list of side-record dicts in match order (side 1 then side 2),
        each with keys ``match_id``, ``side``, ``team_id``, ``team_name``,
        ``roster`` (a ``frozenset`` of ids or ``None``), ``reason`` (a
        fixed unresolved reason or ``None``) and ``detail`` (a human
        detail or ``None``).

    Raises:
        Nothing of its own; pandas indexing/type errors propagate.
    """
    sides: list[dict[str, Any]] = []
    pms_ids = pms_df["match_id"].astype(str)
    for _, row in matches_df.iterrows():
        match_id = str(row["match_id"])
        same_names = row["team1_name"] == row["team2_name"]
        for side_num, team_key in ((1, "team1"), (2, "team2")):
            team_id = row[f"{team_key}_id"]
            team_name = row[f"{team_key}_name"]
            if same_names:
                sides.append(
                    {
                        "match_id": match_id,
                        "side": side_num,
                        "team_id": team_id,
                        "team_name": team_name,
                        "roster": None,
                        "reason": _R_INDISTINGUISHABLE,
                        "detail": "team names are identical",
                    }
                )
                continue
            match_rows = pms_df[pms_ids == match_id]
            if match_rows.empty:
                sides.append(
                    {
                        "match_id": match_id,
                        "side": side_num,
                        "team_id": team_id,
                        "team_name": team_name,
                        "roster": None,
                        "reason": _R_INCOMPLETE,
                        "detail": "no player rows",
                    }
                )
                continue
            first_map = match_rows["map_index"].min()
            side_rows = match_rows[
                (match_rows["map_index"] == first_map)
                & (match_rows["team_name"] == team_name)
            ]
            ids = side_rows["player_id"]
            null_count = int(ids.isna().sum())
            roster = frozenset(ids.dropna().astype(str).unique())
            if len(roster) == 5 and null_count == 0:
                sides.append(
                    {
                        "match_id": match_id,
                        "side": side_num,
                        "team_id": team_id,
                        "team_name": team_name,
                        "roster": roster,
                        "reason": None,
                        "detail": None,
                    }
                )
            else:
                sides.append(
                    {
                        "match_id": match_id,
                        "side": side_num,
                        "team_id": team_id,
                        "team_name": team_name,
                        "roster": None,
                        "reason": _R_INCOMPLETE,
                        "detail": (
                            f"found {len(roster)} distinct ids "
                            f"({null_count} null)"
                        ),
                    }
                )
    return sides


def _check_player_ids(player_ids: Any, index: int) -> None:
    """Validate an override's optional ``player_ids`` list (exit 2).

    Args:
        player_ids: The value to validate.
        index: The 0-based entry index, for the error message.

    Returns:
        None.

    Raises:
        OverridesError: If ``player_ids`` is not exactly five distinct
            non-empty strings.
    """
    if not isinstance(player_ids, list) or len(player_ids) != 5:
        raise OverridesError(f"overrides[{index}]: player_ids must be 5")
    if any(not isinstance(p, str) or not p for p in player_ids):
        raise OverridesError(
            f"overrides[{index}]: player_ids must be non-empty strings"
        )
    if len(set(player_ids)) != 5:
        raise OverridesError(
            f"overrides[{index}]: player_ids must be distinct"
        )


def load_overrides(path: str | Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Load and structurally validate the checked-in overrides file.

    The file is ``{"schema_version": 1, "overrides": [...]}``. Each entry
    has a string ``match_id``, an int ``side`` in ``{1, 2}``, an
    ``action`` in ``{"roster", "new", "continue"}``, a non-empty string
    ``reason``, and action-specific keys: ``player_ids`` (five distinct
    non-empty strings) for ``roster`` (and optionally for ``continue``/
    ``new``), and ``from_match_id``/``from_side`` for ``continue``.

    Args:
        path: The overrides file path.

    Returns:
        A dict keyed by ``(match_id, side)`` mapping to the entry dict.

    Raises:
        OverridesError: On any structural violation (unknown schema
            version, unknown action, missing/empty reason, duplicate
            ``(match_id, side)``, malformed ``player_ids``, or a
            ``continue`` missing its ``from`` keys).
        FileNotFoundError / json.JSONDecodeError / TypeError: Propagated
            from reading/parsing a missing or non-object file.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise OverridesError("overrides schema_version must be 1")
    entries = raw.get("overrides")
    if not isinstance(entries, list):
        raise OverridesError("overrides must be a list")

    out: dict[tuple[str, int], dict[str, Any]] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise OverridesError(f"overrides[{index}] must be an object")
        match_id = entry.get("match_id")
        side = entry.get("side")
        action = entry.get("action")
        reason = entry.get("reason")
        if not isinstance(match_id, str) or not match_id:
            raise OverridesError(f"overrides[{index}] match_id missing")
        if side not in (1, 2) or type(side) is not int:
            raise OverridesError(f"overrides[{index}] side must be 1 or 2")
        if action not in ("roster", "new", "continue"):
            raise OverridesError(
                f"overrides[{index}] unknown action {action!r}"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise OverridesError(f"overrides[{index}] reason missing")

        key = (match_id, side)
        if key in out:
            raise OverridesError(
                f"overrides[{index}] duplicates (match_id, side) {key!r}"
            )

        if "player_ids" in entry:
            _check_player_ids(entry["player_ids"], index)
        if action == "roster" and "player_ids" not in entry:
            raise OverridesError(
                f"overrides[{index}] roster action needs player_ids"
            )
        if action == "continue":
            from_match_id = entry.get("from_match_id")
            from_side = entry.get("from_side")
            if not isinstance(from_match_id, str) or (
                from_side not in (1, 2) or type(from_side) is not int
            ):
                raise OverridesError(
                    f"overrides[{index}] continue needs "
                    "from_match_id and from_side"
                )
        out[key] = entry
    return out


def _sorted_match_order(
    matches_df: pd.DataFrame, dates: pd.Series
) -> list[int]:
    """Return row indices sorted by ``(date, match_id)``.

    Args:
        matches_df: The ``matches`` table.
        dates: The parsed date column, aligned to ``matches_df``.

    Returns:
        A list of positional indices, oldest first, ties broken by
        ``match_id`` as a string.

    Raises:
        Nothing (``dates`` is already null-checked by the caller).
    """
    return sorted(
        range(len(matches_df)),
        key=lambda i: (dates.iloc[i], str(matches_df["match_id"].iloc[i])),
    )


def resolve_identities(
    sides: list[dict[str, Any]],
    overrides: dict[tuple[str, int], dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    int,
]:
    """Run the roster-only, chained identity resolution.

    Processes ``sides`` in order (already chronological). Each side either
    continues an identity (>= 3 overlap), founds a new one (0
    candidates), or — with 2+ candidates — continues the one whose last
    appearance is most recent (a recency tie, an incomplete roster, or
    both sides claiming one identity stays unresolved). Overrides force a
    roster, a new identity, or a continuation. Every recency pick is
    recorded as a ``disambiguate`` event (see :func:`build_report` for
    the count). "Most recent" is the candidate whose last founded or
    continued match is latest in ``(date, match_id)`` order, counted per
    match (not per side), so the two sides of one match tie. If the
    second pass later drops a recency-picked side because both sides of
    one match landed on the same identity, its ``disambiguate`` event
    stays in ``events`` while the side also appears in ``unresolved``.

    Args:
        sides: The side records from :func:`build_side_rosters`, sorted
            chronologically (side 1 then side 2 within a match).
        overrides: The validated overrides dict from
            :func:`load_overrides`.

    Returns:
        A ``(rows, events, unresolved, overrides_applied)`` tuple:
        ``rows`` are the per-side table rows, ``events`` the
        chronological identity events (``new``, ``carry``,
        ``terminate`` and ``disambiguate``; the latter carries
        ``identity_id``, ``retained``, ``candidates`` — a list of
        ``{identity_id, retained, last_match_id}`` sorted by
        ``identity_id`` — and ``max_overlap``), ``unresolved`` the
        unresolved-side records, and ``overrides_applied`` the count of
        applied overrides.

    Raises:
        Nothing of its own; the inputs are already validated.
    """
    identities: dict[str, _Identity] = {}
    side_identity: dict[tuple[str, int], str] = {}
    terminated: set[str] = set()
    rows: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    overrides_applied = 0
    match_seq = -1
    prev_match_id = None

    def add_unresolved(side, reason, detail):
        unresolved.append(
            {
                "match_id": side["match_id"],
                "side": side["side"],
                "team_id": side["team_id"],
                "team_name": side["team_name"],
                "reason": reason,
                "detail": detail,
            }
        )

    def emit_terminations(side, roster, resolved_id):
        for other_id, other in list(identities.items()):
            if (
                other_id != resolved_id
                and other.last_team_id is not None
                and other.last_team_id == side["team_id"]
                and other_id not in terminated
            ):
                terminated.add(other_id)
                events.append(
                    {
                        "type": "terminate",
                        "identity_id": other_id,
                        "overlap": len(other.last_roster & roster),
                        "new_identity_id": resolved_id,
                    }
                )

    def resolve_new(side, roster, decision):
        identity_id = f"{side['team_id'] or 'noid'}@{side['match_id']}"
        emit_terminations(side, roster, identity_id)
        identities[identity_id] = _Identity(
            identity_id=identity_id,
            last_roster=roster,
            last_match_id=side["match_id"],
            last_team_id=side["team_id"],
            last_team_name=side["team_name"],
            last_seq=match_seq,
        )
        events.append(
            {
                "type": "new",
                "identity_id": identity_id,
                "match_id": side["match_id"],
                "team_id": side["team_id"],
                "team_name": side["team_name"],
            }
        )
        side_identity[(side["match_id"], side["side"])] = identity_id
        rows.append(
            {
                "match_id": side["match_id"],
                "side": side["side"],
                "team_id": side["team_id"],
                "team_name": side["team_name"],
                "team_identity_id": identity_id,
                "decision": decision,
                "retained": None,
            }
        )

    def resolve_continue(side, roster, identity, decision, retained):
        emit_terminations(side, roster, identity.identity_id)
        if identity.last_team_id != side["team_id"]:
            events.append(
                {
                    "type": "carry",
                    "identity_id": identity.identity_id,
                    "from_team_id": identity.last_team_id,
                    "from_team_name": identity.last_team_name,
                    "to_team_id": side["team_id"],
                    "to_team_name": side["team_name"],
                    "retained": retained,
                }
            )
        identity.last_roster = roster
        identity.last_match_id = side["match_id"]
        identity.last_team_id = side["team_id"]
        identity.last_team_name = side["team_name"]
        identity.last_seq = match_seq
        side_identity[(side["match_id"], side["side"])] = identity.identity_id
        rows.append(
            {
                "match_id": side["match_id"],
                "side": side["side"],
                "team_id": side["team_id"],
                "team_name": side["team_name"],
                "team_identity_id": identity.identity_id,
                "decision": decision,
                "retained": retained,
            }
        )

    for side in sides:
        if side["match_id"] != prev_match_id:
            prev_match_id = side["match_id"]
            match_seq += 1
        key = (side["match_id"], side["side"])
        override = overrides.get(key)
        roster = side["roster"]
        incomplete = side["reason"]

        if override is not None:
            overrides_applied += 1
            if override.get("player_ids") is not None:
                roster = frozenset(override["player_ids"])
                incomplete = None

        if incomplete is not None:
            add_unresolved(side, incomplete, side["detail"])
            continue

        assert roster is not None and len(roster) == 5

        if override is not None and override["action"] == "new":
            resolve_new(side, roster, "override_new")
            continue
        if override is not None and override["action"] == "continue":
            from_key = (override["from_match_id"], override["from_side"])
            src_id = side_identity.get(from_key)
            if src_id is None:
                add_unresolved(
                    side, _R_SOURCE, f"source {from_key!r} unresolved"
                )
                continue
            identity = identities[src_id]
            retained = len(identity.last_roster & roster)
            resolve_continue(
                side, roster, identity, "override_continue", retained
            )
            continue

        prefix = ""
        if override is not None and override["action"] == "roster":
            prefix = "override_roster_"
        candidates = [
            iid
            for iid, identity in identities.items()
            if len(identity.last_roster & roster) >= _MIN_RETAINED
        ]
        if len(candidates) == 0:
            resolve_new(side, roster, f"{prefix}new")
        elif len(candidates) == 1:
            retained = len(identities[candidates[0]].last_roster & roster)
            resolve_continue(
                side, roster, identities[candidates[0]], f"{prefix}continue",
                retained,
            )
        else:
            max_seq = max(identities[iid].last_seq for iid in candidates)
            newest = [
                iid
                for iid in candidates
                if identities[iid].last_seq == max_seq
            ]
            if len(newest) == 1:
                chosen = newest[0]
                retained = len(identities[chosen].last_roster & roster)
                events.append(
                    {
                        "type": "disambiguate",
                        "match_id": side["match_id"],
                        "side": side["side"],
                        "team_id": side["team_id"],
                        "team_name": side["team_name"],
                        "identity_id": chosen,
                        "retained": retained,
                        "candidates": sorted(
                            (
                                {
                                    "identity_id": iid,
                                    "retained": len(
                                        identities[iid].last_roster
                                        & roster
                                    ),
                                    "last_match_id": identities[
                                        iid
                                    ].last_match_id,
                                }
                                for iid in candidates
                            ),
                            key=lambda c: c["identity_id"],
                        ),
                        "max_overlap": retained
                        == max(
                            len(identities[iid].last_roster & roster)
                            for iid in candidates
                        ),
                    }
                )
                resolve_continue(
                    side,
                    roster,
                    identities[chosen],
                    f"{prefix}continue_recent",
                    retained,
                )
            else:
                detail = ", ".join(
                    f"{iid}:{len(identities[iid].last_roster & roster)}"
                    for iid in candidates
                )
                detail += " (recency tie)"
                add_unresolved(side, _R_MULTIPLE, detail)

    # Second pass: if both sides of a match resolved to the same identity,
    # mark both unresolved and drop their rows.
    by_match: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_match.setdefault(row["match_id"], []).append(row)
    drop_keys: set[tuple[str, int]] = set()
    for match_rows in by_match.values():
        if len(match_rows) == 2 and (
            match_rows[0]["team_identity_id"]
            == match_rows[1]["team_identity_id"]
        ):
            identity_id = match_rows[0]["team_identity_id"]
            for row in match_rows:
                drop_keys.add((row["match_id"], row["side"]))
                add_unresolved(
                    {
                        "match_id": row["match_id"],
                        "side": row["side"],
                        "team_id": row["team_id"],
                        "team_name": row["team_name"],
                    },
                    _R_BOTH_SAME,
                    f"identity {identity_id}",
                )
    rows = [
        row
        for row in rows
        if (row["match_id"], row["side"]) not in drop_keys
    ]

    return rows, events, unresolved, overrides_applied


def build_report(
    matches: int,
    sides: int,
    rows: list[dict[str, Any]],
    events: list[dict[str, Any]],
    unresolved: list[dict[str, Any]],
    overrides_applied: int,
) -> dict[str, Any]:
    """Assemble the identity-transition report dict.

    Args:
        matches: The number of matches processed.
        sides: The number of sides processed.
        rows: The resolved per-side rows.
        events: The identity events.
        unresolved: The unresolved-side records.
        overrides_applied: The number of overrides applied.

    Returns:
        A JSON-serializable report dict whose keys are ``schema_version``,
        ``n_matches``, ``n_sides``, ``n_identities``, ``events``,
        ``unresolved``, ``overrides_applied`` and ``n_disambiguated``
        (the count of ``disambiguate`` events in ``events``).

    Raises:
        Nothing.
    """
    return {
        "schema_version": 1,
        "n_matches": matches,
        "n_sides": sides,
        "n_identities": len({row["team_identity_id"] for row in rows}),
        "events": events,
        "unresolved": unresolved,
        "overrides_applied": overrides_applied,
        "n_disambiguated": sum(
            1 for event in events if event["type"] == "disambiguate"
        ),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the resolve_identities.py command line.

    Args:
        argv: The argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (default ``"v1"``),
        ``output_dir`` (default ``"data"``) and ``overrides`` (default
        the repo-root ``team_identity_overrides.json``).

    Raises:
        SystemExit: On invalid arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Assign a team_identity_id to every match side under the "
            "standing three-player rule and write team_identities.parquet "
            "plus identity_transitions.json."
        )
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="input/output subdirectory name under --output-dir "
        "(default: v1)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="parent directory the version subdirectory lives under "
        "(default: data)",
    )
    parser.add_argument(
        "--overrides",
        default=str(
            Path(__file__).resolve().parent.parent
            / "team_identity_overrides.json"
        ),
        help="path to the checked-in overrides file (default: repo root)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the identity resolver and return its exit code.

    Args:
        argv: The argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        ``0`` when every side resolved, ``1`` on an input error, ``2`` on
        an invalid overrides file, ``3`` when at least one side is
        unresolved (the report is written, the table is not). A recency
        pick is not an error and does not produce exit 3; it is logged
        at WARNING and recorded as a ``disambiguate`` event.

    Raises:
        OSError: If the report cannot be written.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )

    output_dir = Path(args.output_dir)
    version_dir = output_dir / args.version

    # D4 stale-output safety: drop any previous table before anything
    # else, so an early exit (invalid overrides, missing tables) can
    # never leave a usable-looking table behind.
    table_path = version_dir / _TABLE_FILENAME
    if table_path.exists():
        table_path.unlink()

    try:
        overrides = load_overrides(args.overrides)
    except (OSError, ValueError, OverridesError) as exc:
        print(
            f"resolve-identities: ERROR — invalid overrides: {exc}",
            file=sys.stderr,
        )
        return 2

    matches_path = version_dir / "matches.parquet"
    pms_path = version_dir / "player_map_stats.parquet"
    try:
        matches_df = pd.read_parquet(matches_path)
        pms_df = pd.read_parquet(pms_path)
    except OSError as exc:
        print(
            f"resolve-identities: ERROR — cannot read input: {exc}",
            file=sys.stderr,
        )
        return 1

    try:
        asof.require_columns(matches_df, _MATCHES_COLUMNS, "matches")
        asof.require_columns(pms_df, _PMS_COLUMNS, "player_map_stats")
    except KeyError as exc:
        print(f"resolve-identities: ERROR — {exc}", file=sys.stderr)
        return 1

    if matches_df.empty:
        print("resolve-identities: ERROR — zero matches", file=sys.stderr)
        return 1

    try:
        dates = asof.parse_date_column(matches_df["date"])
    except ValueError as exc:
        print(f"resolve-identities: ERROR — {exc}", file=sys.stderr)
        return 1

    order = _sorted_match_order(matches_df, dates)
    sorted_matches = matches_df.iloc[order].reset_index(drop=True)
    sides = build_side_rosters(sorted_matches, pms_df)

    # Validate override targets/from against the data (exit 2).
    side_keys = {(s["match_id"], s["side"]) for s in sides}
    side_positions = {
        (s["match_id"], s["side"]): i for i, s in enumerate(sides)
    }
    try:
        for key, entry in overrides.items():
            if key not in side_keys:
                raise OverridesError(f"override target {key!r} not in data")
            if entry["action"] == "continue":
                from_key = (entry["from_match_id"], entry["from_side"])
                if from_key not in side_keys:
                    raise OverridesError(
                        f"override from {from_key!r} not in data"
                    )
                if side_positions[from_key] >= side_positions[key]:
                    raise OverridesError(
                        f"override from {from_key!r} is not before {key!r}"
                    )
    except OverridesError as exc:
        print(
            f"resolve-identities: ERROR — invalid overrides: {exc}",
            file=sys.stderr,
        )
        return 2

    rows, events, unresolved, applied = resolve_identities(sides, overrides)

    for event in events:
        if event["type"] != "disambiguate":
            continue
        candidates_txt = ", ".join(
            f"{c['identity_id']}:{c['retained']}"
            for c in event["candidates"]
        )
        suffix = (
            "" if event["max_overlap"] else " [chosen overlap below max]"
        )
        logger.warning(
            "disambiguated: match %s side %s (%s) -> %s by recency; "
            "candidates %s%s",
            event["match_id"],
            event["side"],
            event["team_name"],
            event["identity_id"],
            candidates_txt,
            suffix,
        )

    report = build_report(
        matches=len(sorted_matches),
        sides=len(sides),
        rows=rows,
        events=events,
        unresolved=unresolved,
        overrides_applied=applied,
    )
    report_path = version_dir / _REPORT_FILENAME
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Stale-output safety was handled at the top of main; write only on
    # a fully-resolved run.
    logger.info(
        "resolved %d matches (%d sides) into %d identities; "
        "overrides_applied=%d unresolved=%d",
        len(sorted_matches),
        len(sides),
        report["n_identities"],
        applied,
        len(unresolved),
    )

    if unresolved:
        for u in unresolved:
            logger.warning(
                "unresolved: match %s side %s (%s): %s — %s",
                u["match_id"],
                u["side"],
                u["team_name"],
                u["reason"],
                u["detail"],
            )
        return 3

    table_df = pd.DataFrame(rows, columns=_TABLE_COLUMNS)
    table_df.to_parquet(table_path, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
