"""Off-season roster-churn feature for continued identities (M46a).

The existing live ``roster_decay_diff`` column
(:func:`features.h2h_context.batched_roster_decay_diff`) compares a
team's two most recent maps; in a Bo3/Bo5 both maps belong to the same
match with the same five players, so it fires on only a handful of the
whole corpus and is effectively dead. Off-season roster changes happen
between seasons and are invisible to that comparison.

This module implements an opt-in off-season churn estimator for
continued identities (the three-player rule). Let ``R`` be a match row
for team ``T`` at query date ``t`` and season ``S`` (the int
``matches_df["season"]`` column). A side's roster for a match is the
five distinct non-null ``player_id`` values on the match's lowest
``map_index`` among all of its ``player_map_stats`` rows, restricted to
that side's ``team_name``; a side whose roster is not exactly five
distinct non-null ids has no roster. If ``(match_id, side)`` is in the
policy's roster overrides, that override roster is used verbatim even
when the lineup was incomplete (mirroring
:func:`drivers.resolve_identities.resolve_identities`). Only completed
matches contribute history entries; an override for an unknown match id
is ignored. Entries are ordered by ``(date_ns, str(match_id))``.

Churn for one row side is defined as follows. ``prev`` is the latest
history entry of ``T`` with ``date_ns < t`` and ``season < S``.
``opener`` is the earliest entry of ``T`` with ``season == S`` and
either ``date_ns < t`` or (when ``strict_opener`` is false) the
own-match opener ``match_id == R``. If either side is missing, the
churn is ``None`` and the value is ``0.0``. Otherwise, in float64 and
in exactly this operand order::

    inter = len(prev.roster & opener.roster)
    union = len(prev.roster | opener.roster)
    churn = 1.0 - inter / union
    days = (t_ns - opener.date_ns) // NS_PER_DAY
    multiplier = 1.0 if math.isinf(h) else 0.5 ** (days / h)
    value = churn * multiplier

The emitted column is ``value_A - value_B`` (A = ``team1_id``,
B = ``team2_id``).

Information timing (stated assumption): with the own-match opener the
first match of a season uses that match's own first-map lineup, which
is the same information the identity key for that match already
consumes. It contains no outcome data, and the strict-opener option
measures how much of any gain depends on it.

Relationship to M55 and M46.5 (no double counting): M46 is strictly
within an identity and covers only identities that survive the
off-season (a continued identity retains 3, 4 or 5 of its five
players, so churn is in {4/7, 1/3, 0}). A roster that keeps fewer than
three players is a new identity with no prior roster under that key,
so its churn is zero; M55's player-based cold-start prior applies only
to keys with no history. The two sets are therefore disjoint per
(identity, season). M46.5 will decide what a rebuilt roster is using
players' histories elsewhere; this module never reads a player's
history on another team.

**M46b events (task 154).** ``season_opener_churn_events`` emits one
``(team_id, match_id, date_ns, churn)`` event per continued identity
and season: the opener is the identity's first entry of that season
in entry order, the prior entry is the last earlier entry with
``season < S`` and ``date_ns < opener.date_ns``, and the churn is the
same ``_churn_components`` arithmetic at the opener date (multiplier
1.0). New identities have no prior entry and so no event; churn-0
events are emitted for counting. ``ChurnEloPolicy`` carries the
regression strength ``rho`` and the normalised roster overrides.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils import asof

# Nanoseconds in one day, used for whole-day flooring of date offsets.
NS_PER_DAY = 86_400_000_000_000

_MATCH_REQUIRED = (
    "match_id",
    "date",
    "status",
    "season",
    "team1_id",
    "team2_id",
    "team1_name",
    "team2_name",
)
_PMS_REQUIRED = ("match_id", "map_index", "player_id", "team_name")


def _to_ns_int64(values) -> np.ndarray:
    """Convert datetime-like values to int64 nanoseconds since the epoch.

    The conversion is unit-agnostic: values parse to
    ``datetime64[ns]`` on pandas 2 but ``datetime64[us]`` on pandas 3,
    so absolute-unit arithmetic (whole-day flooring) must convert
    through this helper rather than reading the raw int64 view. This is
    a local reimplementation (no sibling-feature import).

    Args:
        values: A ``pandas.Series``, ``DatetimeIndex``, numpy array or
            sequence of naive datetime64 values in any unit.

    Returns:
        A numpy ``int64`` array of nanoseconds since the Unix epoch,
        shaped like ``values``.

    Raises:
        ValueError: If the values cannot be cast to
            ``datetime64[ns]``.
        TypeError: If numpy rejects the input type during the cast.
    """
    return np.asarray(values).astype("datetime64[ns]").astype(np.int64)


def _normalize_once(
    match_id: object, side: object, players: object
) -> tuple[str, int, tuple[str, ...]]:
    """Validate and normalise one roster-override entry.

    Args:
        match_id: The candidate match id (must be a non-empty ``str``).
        side: The candidate side (a non-bool int in ``{1, 2}``).
        players: An iterable of exactly five distinct non-empty string
            player ids.

    Returns:
        A ``(match_id, side, players)`` triple with ``side`` as an
        ``int`` and ``players`` a sorted tuple of strings.

    Raises:
        ValueError: If ``match_id``, ``side`` or ``players`` violates
            the stated constraints (including duplicate players).
    """
    if not isinstance(match_id, str) or not match_id:
        raise ValueError(
            f"roster override match_id must be a non-empty str, "
            f"got {match_id!r}"
        )
    if (
        isinstance(side, (bool, np.bool_))
        or not isinstance(side, (int, np.integer))
        or int(side) not in (1, 2)
    ):
        raise ValueError(
            f"roster override side must be int 1 or 2, got {side!r}"
        )
    if isinstance(players, (str, bytes)):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "roster override players must be an iterable of 5 ids, "
            "not a string"
        )
    try:
        player_list = list(players)
    except TypeError as exc:
        raise ValueError(
            f"roster override players is not iterable: {players!r}"
        ) from exc
    if len(player_list) != 5:
        raise ValueError(
            "roster override needs exactly 5 players, got "
            f"{len(player_list)}: {players!r}"
        )
    for player in player_list:
        if not isinstance(player, str) or not player:
            raise ValueError(
                "roster override players must be non-empty strings, "
                f"got {player!r}"
            )
    if len(set(player_list)) != 5:
        raise ValueError(
            "roster override players must be distinct: "
            f"{players!r}"
        )
    return str(match_id), int(side), tuple(sorted(player_list))


def _normalize_roster_overrides(roster_overrides) -> tuple:
    """Normalise an override input to a sorted tuple of triples.

    Args:
        roster_overrides: Either an iterable of
            ``(match_id, side, players)`` triples or a mapping
            ``{(match_id, side): players}``.

    Returns:
        A tuple of ``(match_id: str, side: int, players: tuple[str,
        ...])`` entries sorted by ``(match_id, side)``.

    Raises:
        ValueError: If any entry is malformed, a players sequence is
            not exactly five distinct non-empty strings, or a
            ``(match_id, side)`` pair is duplicated.
    """
    entries: list[tuple[str, int, tuple[str, ...]]] = []
    if isinstance(roster_overrides, Mapping):
        for key, players in roster_overrides.items():
            if not isinstance(key, (tuple, list)) or len(key) != 2:
                raise ValueError(
                    "roster override mapping keys must be "
                    f"(match_id, side), got {key!r}"
                )
            entries.append(_normalize_once(key[0], key[1], players))
    else:
        if isinstance(roster_overrides, (str, bytes)):
            raise ValueError(  # noqa: TRY004
                "roster_overrides must be an iterable of triples or a "
                "mapping"
            )
        try:
            iterator = iter(roster_overrides)
        except TypeError as exc:
            raise ValueError(
                "roster_overrides must be an iterable of triples or a "
                "mapping"
            ) from exc
        for entry in iterator:
            if isinstance(entry, (str, bytes)):
                raise ValueError(  # noqa: TRY004
                    "roster override entry must be a triple, got "
                    f"{entry!r}"
                )
            try:
                values = list(entry)
            except TypeError as exc:
                raise ValueError(
                    "roster override entry must be a triple, got "
                    f"{entry!r}"
                ) from exc
            if len(values) != 3:
                raise ValueError(
                    "roster override entry must be "
                    f"(match_id, side, players), got {entry!r}"
                )
            entries.append(
                _normalize_once(values[0], values[1], values[2])
            )
    seen: set[tuple[str, int]] = set()
    for match_id, side, _players in entries:
        key = (match_id, side)
        if key in seen:
            raise ValueError(
                f"duplicate roster override for {key!r}"
            )
        seen.add(key)
    entries.sort(key=lambda item: (item[0], item[1]))
    return tuple(entries)


@dataclass(frozen=True)
class RosterChurnPolicy:
    """Opt-in policy for the off-season roster-churn feature.

    Args:
        half_life_days: Exponential decay half-life in days. Must be a
            real (not bool), non-NaN, strictly positive number, finite
            or ``math.inf``. Normalised to ``float``.
        strict_opener: When ``True``, only a strictly earlier entry of
            the same season counts as the season opener (the own-match
            opener is excluded). Must be a real ``bool``.
        roster_overrides: Roster overrides, either an iterable of
            ``(match_id, side, players)`` triples or a mapping
            ``{(match_id, side): players}``. Normalised to a sorted
            tuple of ``(match_id, side, players)`` entries.

    Attributes:
        half_life_days: The validated float half-life.
        strict_opener: Whether the own-match opener is excluded.
        roster_overrides: The normalised sorted tuple of overrides.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        ValueError: If any field fails validation.
    """

    half_life_days: float
    strict_opener: bool = False
    roster_overrides: tuple = ()

    def __post_init__(self) -> None:
        """Validate and normalise the frozen policy fields.

        Args:
            Nothing (reads the dataclass fields).

        Returns:
            Nothing (mutates the frozen instance via
            ``object.__setattr__``).

        Raises:
            ValueError: If ``half_life_days`` is not a positive non-NaN
                real, ``strict_opener`` is not a real ``bool``, or
                ``roster_overrides`` is malformed.
        """
        value = self.half_life_days
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, numbers.Real
        ):
            raise ValueError(  # noqa: TRY004
                "half_life_days must be a positive real, "
                f"got {value!r}"
            )
        result = float(value)
        if math.isnan(result) or result <= 0.0:
            raise ValueError(
                "half_life_days must be > 0 and not NaN, "
                f"got {value!r}"
            )
        if type(self.strict_opener) is not bool:
            raise ValueError(
                "strict_opener must be a bool, "
                f"got {self.strict_opener!r}"
            )
        normalized = _normalize_roster_overrides(self.roster_overrides)
        object.__setattr__(self, "half_life_days", result)
        object.__setattr__(self, "roster_overrides", normalized)


def _validate_roster_churn_policy(policy):
    """Validate an optional :class:`RosterChurnPolicy` argument.

    Args:
        policy: ``None``, a :class:`RosterChurnPolicy` instance, or an
            invalid value.

    Returns:
        ``None`` for ``None``, or the validated
        :class:`RosterChurnPolicy` unchanged.

    Raises:
        ValueError: If ``policy`` is neither ``None`` nor a
            :class:`RosterChurnPolicy`.
    """
    if policy is None:
        return None
    if not isinstance(policy, RosterChurnPolicy):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "roster_churn_policy must be a RosterChurnPolicy or None, "
            f"got {policy!r}"
        )
    return policy


@dataclass(frozen=True)
class ChurnEloPolicy:
    """Opt-in churn-scaled Elo regression policy (M46b).

    Args:
        rho: Regression strength; a finite non-bool real in ``(0, 1]``
            normalised to ``float``.
        roster_overrides: Override input accepted by
            :func:`_normalize_roster_overrides`.

    Attributes:
        rho: The validated regression strength.
        roster_overrides: The normalised sorted tuple of overrides.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        ValueError: If ``rho`` fails validation or
            ``roster_overrides`` is malformed.
    """

    rho: float
    roster_overrides: tuple = ()

    def __post_init__(self) -> None:
        """Validate and normalise the frozen policy fields.

        Args:
            Nothing (reads the dataclass fields).

        Returns:
            Nothing (mutates the frozen instance via
            ``object.__setattr__``).

        Raises:
            ValueError: If ``rho`` is a bool, non-real, non-finite,
                ``<= 0`` or ``> 1``, or ``roster_overrides`` is
                malformed.
        """
        value = self.rho
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, numbers.Real
        ):
            raise ValueError(  # noqa: TRY004 — ValueError contract
                f"rho must be a real in (0, 1], got {value!r}"
            )
        rho = float(value)
        if not math.isfinite(rho) or rho <= 0.0 or rho > 1.0:
            raise ValueError(
                f"rho must be a finite real in (0, 1], got {value!r}"
            )
        normalized = _normalize_roster_overrides(self.roster_overrides)
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "roster_overrides", normalized)


def _validate_churn_elo_policy(policy):
    """Validate an optional :class:`ChurnEloPolicy` argument.

    Args:
        policy: ``None``, a :class:`ChurnEloPolicy` instance, or an
            invalid value.

    Returns:
        ``None`` for ``None``, or the validated
        :class:`ChurnEloPolicy` unchanged.

    Raises:
        ValueError: If ``policy`` is neither ``None`` nor a
            :class:`ChurnEloPolicy`.
    """
    if policy is None:
        return None
    if not isinstance(policy, ChurnEloPolicy):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "churn_elo_policy must be a ChurnEloPolicy or None, "
            f"got {policy!r}"
        )
    return policy


def side_roster_entries(
    matches_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    roster_overrides=(),
) -> pd.DataFrame:
    """Build the per-match-side roster history entries (D6).

    Args:
        matches_df: The identity-re-keyed ``matches`` table; needs
            ``match_id``, ``date``, ``status``, ``season``,
            ``team1_id``, ``team2_id``, ``team1_name`` and
            ``team2_name``. Only ``status == "completed"`` matches
            contribute entries; the team key is the side's
            ``team1_id`` / ``team2_id``.
        player_map_stats_df: The ``player_map_stats`` table; needs
            ``match_id``, ``map_index``, ``player_id`` and
            ``team_name``.
        roster_overrides: Override input accepted by
            :func:`_normalize_roster_overrides` (default empty).

    Returns:
        A ``pandas.DataFrame`` with columns ``team_id``, ``match_id``
        (str), ``side`` (int), ``date_ns`` (int64), ``season`` (int)
        and ``roster`` (``frozenset`` of str), sorted by
        ``(date_ns, match_id)`` with a stable sort.

    Raises:
        KeyError: If either table lacks a required column.
        ValueError: If a completed match has a null ``season``, or any
            date is null/unparseable, or the overrides are malformed.
    """
    asof.require_columns(matches_df, _MATCH_REQUIRED, "matches_df")
    asof.require_columns(
        player_map_stats_df, _PMS_REQUIRED, "player_map_stats_df"
    )
    overrides = {
        (match_id, side): frozenset(players)
        for match_id, side, players in _normalize_roster_overrides(
            roster_overrides
        )
    }
    parsed_dates = asof.parse_date_column(matches_df["date"])
    date_ns_values = _to_ns_int64(parsed_dates)
    pms = player_map_stats_df
    pms_mid_arr = pms["match_id"].astype(str).to_numpy()
    pms_map_arr = pms["map_index"].to_numpy()
    pms_team_arr = pms["team_name"].to_numpy()
    pms_id_null = pms["player_id"].isna().to_numpy()
    pms_id_str = pms["player_id"].astype(str).to_numpy()
    team_not_null = pms["team_name"].notna().to_numpy()
    first_map_by_match: dict[str, object] = {}
    for idx in range(len(pms_mid_arr)):
        mid = pms_mid_arr[idx]
        map_index = pms_map_arr[idx]
        prev = first_map_by_match.get(mid)
        if prev is None or map_index < prev:
            first_map_by_match[mid] = map_index
    side_rosters: dict[tuple, list] = {}
    for idx in range(len(pms_mid_arr)):
        mid = pms_mid_arr[idx]
        first_map = first_map_by_match.get(mid)
        if first_map is None or pms_map_arr[idx] != first_map:
            continue
        if not team_not_null[idx]:
            continue
        key = (mid, pms_team_arr[idx])
        entry = side_rosters.get(key)
        if entry is None:
            entry = [set(), 0]
            side_rosters[key] = entry
        if pms_id_null[idx]:
            entry[1] += 1
        else:
            entry[0].add(pms_id_str[idx])
    rows = []
    for index, row in enumerate(
        matches_df.itertuples(index=False)
    ):
        if row.status != "completed":
            continue
        season_raw = row.season
        if pd.isna(season_raw):
            raise ValueError(
                "completed match "
                f"{str(row.match_id)!r} has a null season"
            )
        season = int(season_raw)
        match_id = str(row.match_id)
        date_ns = int(date_ns_values[index])
        same_names = row.team1_name == row.team2_name
        first_map = first_map_by_match.get(match_id)
        for side_num, team_id, team_name in (
            (1, row.team1_id, row.team1_name),
            (2, row.team2_id, row.team2_name),
        ):
            override = overrides.get((match_id, side_num))
            if override is not None:
                roster = override
            elif same_names or first_map is None:
                roster = None
            else:
                entry = side_rosters.get((match_id, team_name))
                if entry is None:
                    roster = None
                else:
                    ids_set, null_count = entry
                    if len(ids_set) == 5 and null_count == 0:
                        roster = frozenset(ids_set)
                    else:
                        roster = None
            if roster is None:
                continue
            rows.append(
                {
                    "team_id": team_id,
                    "match_id": match_id,
                    "side": int(side_num),
                    "date_ns": date_ns,
                    "season": season,
                    "roster": roster,
                }
            )
    columns = [
        "team_id",
        "match_id",
        "side",
        "date_ns",
        "season",
        "roster",
    ]
    if not rows:
        return pd.DataFrame(
            {
                "team_id": pd.Series(dtype=object),
                "match_id": pd.Series(dtype=str),
                "side": pd.Series(dtype=int),
                "date_ns": pd.Series(dtype="int64"),
                "season": pd.Series(dtype=int),
                "roster": pd.Series(dtype=object),
            },
            columns=columns,
        )
    frame = pd.DataFrame(rows, columns=columns)
    frame = frame.sort_values(
        ["date_ns", "match_id"], kind="stable"
    ).reset_index(drop=True)
    return frame


@dataclass(frozen=True)
class OffseasonChurn:
    """One row side's off-season churn computation.

    Args:
        team_id: The queried identity feature key.
        match_id: The queried match id (str).
        date: The query date as passed by the caller.
        season: The queried match's int season.
        prev_match_id: The pre-season prior entry's match id, or
            ``None``.
        opener_match_id: The season-opener entry's match id, or
            ``None``.
        churn: The raw ``1 - Jaccard`` churn, or ``None`` when either
            entry is missing.
        days_since_opener: Whole days from the opener to the query date,
            or ``None``.
        multiplier: The decay multiplier, or ``None``.
        value: The decayed churn value (``0.0`` when unavailable).

    Attributes:
        team_id: The queried identity feature key.
        match_id: The queried match id.
        date: The query date.
        season: The queried season.
        prev_match_id: Prior-roster match id or ``None``.
        opener_match_id: Opener match id or ``None``.
        churn: Raw churn or ``None``.
        days_since_opener: Days since opener or ``None``.
        multiplier: Decay multiplier or ``None``.
        value: Decayed churn value.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        Nothing (no validation in the dataclass).
    """

    team_id: object
    match_id: str
    date: object
    season: int
    prev_match_id: str | None
    opener_match_id: str | None
    churn: float | None
    days_since_opener: int | None
    multiplier: float | None
    value: float


def _churn_components(
    prev_roster: frozenset,
    opener_roster: frozenset,
    t_ns: int,
    opener_date_ns: int,
    half_life_days: float,
) -> tuple[float, int, float, float]:
    """Compute the D7 churn arithmetic in exactly the stated order.

    Args:
        prev_roster: The prior-season roster set.
        opener_roster: The season-opener roster set.
        t_ns: Query date as int64 nanoseconds since the epoch.
        opener_date_ns: Opener date as int64 nanoseconds.
        half_life_days: Validated positive half-life (may be ``inf``).

    Returns:
        A ``(churn, days, multiplier, value)`` tuple of Python floats
        and int, computed in the pre-registered operand order.

    Raises:
        Nothing.
    """
    inter = len(prev_roster & opener_roster)
    union = len(prev_roster | opener_roster)
    churn = 1.0 - inter / union
    days = (int(t_ns) - int(opener_date_ns)) // NS_PER_DAY
    multiplier = (
        1.0
        if math.isinf(half_life_days)
        else 0.5 ** (days / half_life_days)
    )
    value = churn * multiplier
    return churn, int(days), multiplier, value


def _team_records(
    entries: pd.DataFrame, team_id: object
) -> list[tuple[int, str, int, frozenset]]:
    """Extract one team's ordered history records from entries.

    Args:
        entries: The output of :func:`side_roster_entries`.
        team_id: The identity feature key to filter on.

    Returns:
        A list of ``(date_ns, match_id, season, roster)`` tuples in
        entry order.

    Raises:
        KeyError: If ``entries`` lacks an expected column.
    """
    records = []
    for row in entries.itertuples(index=False):
        if row.team_id == team_id:
            records.append(
                (
                    int(row.date_ns),
                    str(row.match_id),
                    int(row.season),
                    row.roster,
                )
            )
    return records


def _select_prev_opener(
    records: list[tuple[int, str, int, frozenset]],
    t_ns: int,
    season: int,
    match_id: str,
    strict_opener: bool,
) -> tuple[tuple | None, tuple | None]:
    """Select the D7 ``prev`` and ``opener`` entries for one side.

    Args:
        records: The team's ordered entries (from
            :func:`_team_records`).
        t_ns: Query date as int64 nanoseconds.
        season: Query season S.
        match_id: Query match id as str.
        strict_opener: Whether the own-match opener is excluded.

    Returns:
        A ``(prev, opener)`` tuple of records (each possibly ``None``)
        following D7's latest-prior and earliest-opener rules.

    Raises:
        Nothing.
    """
    prev = None
    for record in records:
        if record[0] < t_ns and record[2] < season:
            prev = record
    opener = None
    for record in records:
        if record[2] != season:
            continue
        if record[0] < t_ns or (
            not strict_opener and record[1] == match_id
        ):
            opener = record
            break
    return prev, opener


def team_offseason_churn(
    team_id,
    match_id,
    date,
    matches_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    policy: RosterChurnPolicy,
) -> OffseasonChurn:
    """Compute one row side's off-season roster churn (D7).

    Args:
        team_id: The identity feature key (``team1_id``/``team2_id``
            value) to query.
        match_id: The queried match id (matched against ``matches_df``
            by string); raises if absent.
        date: The query date (ISO-8601 string or timestamp accepted by
            :func:`utils.asof.parse_query_date`).
        matches_df: The identity-re-keyed ``matches`` table.
        player_map_stats_df: The ``player_map_stats`` table.
        policy: A non-``None`` :class:`RosterChurnPolicy`.

    Returns:
        An :class:`OffseasonChurn` for that side, with ``churn``,
        ``days_since_opener`` and ``multiplier`` set to ``None`` and
        ``value`` to ``0.0`` when either ``prev`` or ``opener`` is
        missing.

    Raises:
        ValueError: If ``policy`` is not a
            :class:`RosterChurnPolicy`; if ``match_id`` is absent from
            ``matches_df``; if that match has a null ``season``; or if a
            date is null/unparseable (propagated from
            :func:`utils.asof.parse_query_date` /
            :func:`utils.asof.parse_date_column`).
        KeyError: If a table lacks a required column (propagated from
            :func:`side_roster_entries`).
    """
    validated = _validate_roster_churn_policy(policy)
    if validated is None:
        raise ValueError(
            "team_offseason_churn requires a RosterChurnPolicy"
        )
    match_id_str = str(match_id)
    match_ids = matches_df["match_id"].astype(str)
    selected = matches_df.loc[match_ids == match_id_str]
    if selected.empty:
        raise ValueError(
            f"match_id {match_id_str!r} is not present in matches_df"
        )
    season_raw = selected.iloc[0]["season"]
    if pd.isna(season_raw):
        raise ValueError(
            f"match_id {match_id_str!r} has a null season"
        )
    season = int(season_raw)
    parsed_date = asof.parse_query_date(date)
    t_ns = int(_to_ns_int64([parsed_date])[0])
    entries = side_roster_entries(
        matches_df,
        player_map_stats_df,
        validated.roster_overrides,
    )
    records = _team_records(entries, team_id)
    prev, opener = _select_prev_opener(
        records,
        t_ns,
        season,
        match_id_str,
        validated.strict_opener,
    )
    prev_id = None if prev is None else prev[1]
    opener_id = None if opener is None else opener[1]
    if prev is None or opener is None:
        return OffseasonChurn(
            team_id=team_id,
            match_id=match_id_str,
            date=date,
            season=season,
            prev_match_id=prev_id,
            opener_match_id=opener_id,
            churn=None,
            days_since_opener=None,
            multiplier=None,
            value=0.0,
        )
    churn, days, multiplier, value = _churn_components(
        prev[3],
        opener[3],
        t_ns,
        opener[0],
        validated.half_life_days,
    )
    return OffseasonChurn(
        team_id=team_id,
        match_id=match_id_str,
        date=date,
        season=season,
        prev_match_id=prev_id,
        opener_match_id=opener_id,
        churn=churn,
        days_since_opener=days,
        multiplier=multiplier,
        value=value,
    )


def batched_offseason_churn_diff(
    rows_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    policy: RosterChurnPolicy,
) -> np.ndarray:
    """Return per-row off-season churn differences (A minus B, D7).

    Builds the roster entries once and groups them per identity key. For
    each row side it applies the same D7 rules as
    :func:`team_offseason_churn`: ``prev`` is found by scanning backward
    from the ``searchsorted(dates, t, "left")`` bound for the latest
    entry with ``season < S`` (seasons need not be monotone in date),
    and ``opener`` is the earliest entry with ``season == S`` and
    (``date_ns < t`` or, unless strict, ``match_id == R``). The churn
    arithmetic is the shared :func:`_churn_components` helper, so the
    output is bit-identical to looping the single-row function.

    Args:
        rows_df: The feature rows; needs ``team1_id``, ``team2_id``,
            ``match_id`` and ``date`` columns.
        matches_df: The identity-re-keyed ``matches`` table.
        player_map_stats_df: The ``player_map_stats`` table.
        policy: A non-``None`` :class:`RosterChurnPolicy`.

    Returns:
        A ``(n,)`` float64 numpy array of ``value_A - value_B``.

    Raises:
        ValueError: If ``policy`` is not a
            :class:`RosterChurnPolicy`; if a row's ``match_id`` is
            absent from ``matches_df`` or has a null season; or if a
            date is null/unparseable (propagated from
            :func:`utils.asof.parse_date_column`).
        KeyError: If ``rows_df`` or a table lacks a required column.
    """
    validated = _validate_roster_churn_policy(policy)
    if validated is None:
        raise ValueError(
            "batched_offseason_churn_diff requires a "
            "RosterChurnPolicy"
        )
    asof.require_columns(
        rows_df,
        ("team1_id", "team2_id", "match_id", "date"),
        "rows_df",
    )
    season_by_match: dict[str, object] = {}
    for mid, raw_season in zip(
        matches_df["match_id"].astype(str),
        matches_df["season"],
    ):
        season_by_match[str(mid)] = raw_season
    entries = side_roster_entries(
        matches_df,
        player_map_stats_df,
        validated.roster_overrides,
    )
    groups: dict[object, dict[str, list]] = {}
    for row in entries.itertuples(index=False):
        bucket = groups.setdefault(
            row.team_id,
            {
                "dates": [],
                "match_ids": [],
                "seasons": [],
                "rosters": [],
            },
        )
        bucket["dates"].append(int(row.date_ns))
        bucket["match_ids"].append(str(row.match_id))
        bucket["seasons"].append(int(row.season))
        bucket["rosters"].append(row.roster)
    date_arrays = {
        team: np.asarray(bucket["dates"], dtype=np.int64)
        for team, bucket in groups.items()
    }
    parsed_dates = asof.parse_date_column(rows_df["date"])
    row_date_ns = _to_ns_int64(parsed_dates)
    team1_values = rows_df["team1_id"].to_numpy()
    team2_values = rows_df["team2_id"].to_numpy()
    match_values = rows_df["match_id"].to_numpy()
    half_life = validated.half_life_days
    strict = validated.strict_opener

    def _side_value(
        team_id: object, match_id: str, t_ns: int, season: int
    ) -> float:
        """Compute one side's decayed churn value under D7.

        Args:
            team_id: The identity feature key.
            match_id: The row's match id as str.
            t_ns: Query date as int64 nanoseconds.
            season: Query season S.

        Returns:
            The decayed churn value, or ``0.0`` when unavailable.

        Raises:
            Nothing.
        """
        bucket = groups.get(team_id)
        if bucket is None:
            return 0.0
        dates = date_arrays[team_id]
        bound = int(
            np.searchsorted(dates, np.int64(t_ns), side="left")
        )
        seasons = bucket["seasons"]
        prev = None
        for index in range(bound - 1, -1, -1):
            if seasons[index] < season:
                prev = index
                break
        opener = None
        match_ids = bucket["match_ids"]
        for index in range(len(seasons)):
            if seasons[index] != season:
                continue
            same_match = match_ids[index] == match_id
            if dates[index] < t_ns or (
                not strict and same_match
            ):
                opener = index
                break
        if prev is None or opener is None:
            return 0.0
        _churn, _days, _mult, value = _churn_components(
            bucket["rosters"][prev],
            bucket["rosters"][opener],
            t_ns,
            int(dates[opener]),
            half_life,
        )
        return value

    values = []
    for index in range(len(rows_df)):
        match_id_str = str(match_values[index])
        if match_id_str not in season_by_match:
            raise ValueError(
                f"match_id {match_id_str!r} is not present in "
                "matches_df"
            )
        season_raw = season_by_match[match_id_str]
        if pd.isna(season_raw):
            raise ValueError(
                f"match_id {match_id_str!r} has a null season"
            )
        season = int(season_raw)
        t_ns = int(row_date_ns[index])
        value_a = _side_value(
            team1_values[index], match_id_str, t_ns, season
        )
        value_b = _side_value(
            team2_values[index], match_id_str, t_ns, season
        )
        values.append(value_a - value_b)
    return np.asarray(values, dtype=np.float64)


def season_opener_churn_events(
    matches_df: pd.DataFrame,
    player_map_stats_df: pd.DataFrame,
    roster_overrides=(),
) -> tuple[tuple[str, str, int, float], ...]:
    """Emit one opener churn event per continued identity-season (D2).

    The opener of ``(T, S)`` is T's first entry of season S in entry
    order; ``prev`` is T's last earlier entry with ``season < S`` and
    ``date_ns < opener.date_ns``. Missing prev yields no event (new
    identities and debuts). The churn is
    ``_churn_components(prev, opener, opener.date_ns,
    opener.date_ns, math.inf)[0]``.

    Args:
        matches_df: The identity-re-keyed ``matches`` table (needs
            ``match_id``, ``date``, ``status``, ``season``,
            ``team1_id``, ``team2_id``, ``team1_name`` and
            ``team2_name``).
        player_map_stats_df: The ``player_map_stats`` table (needs
            ``match_id``, ``map_index``, ``player_id`` and
            ``team_name``).
        roster_overrides: Override input accepted by
            :func:`_normalize_roster_overrides` (default empty).

    Returns:
        A tuple of ``(team_id, match_id, date_ns, churn)`` tuples,
        sorted by ``(team_id, date_ns, match_id)``, including churn-0
        events.

    Raises:
        KeyError: If either table lacks a required column
            (propagated from :func:`side_roster_entries`).
        ValueError: If a completed match has a null season, a date is
            null/unparseable, or the overrides are malformed
            (propagated from :func:`side_roster_entries`).
    """
    entries = side_roster_entries(
        matches_df, player_map_stats_df, roster_overrides
    )
    groups: dict[object, list[tuple]] = {}
    for row in entries.itertuples(index=False):
        groups.setdefault(row.team_id, []).append(
            (
                int(row.date_ns),
                str(row.match_id),
                int(row.season),
                row.roster,
            )
        )
    events: list[tuple] = []
    for team_id, records in groups.items():
        seen_seasons: set[int] = set()
        for opener in records:
            season = opener[2]
            if season in seen_seasons:
                continue
            seen_seasons.add(season)
            prev = None
            for record in records:
                if record[2] < season and record[0] < opener[0]:
                    prev = record
            if prev is None:
                continue
            churn = _churn_components(
                prev[3],
                opener[3],
                opener[0],
                opener[0],
                math.inf,
            )[0]
            events.append(
                (
                    str(team_id),
                    str(opener[1]),
                    int(opener[0]),
                    float(churn),
                )
            )
    events.sort(key=lambda item: (item[0], item[2], item[1]))
    return tuple(events)
