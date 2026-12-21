"""P33 pure result-block builder for completed matches.

Turns the materialised matches/maps/veto tables and the append-only
forecast log into :class:`presentation.contract.CompletedFixture`
records: the actual result (veto sequence, per-map scores and labels,
series score) plus, when a usable pre-match forecast exists, the frozen
forecast block and a Python-computed comparison.

**Purity contract (D19).** Every function here is pure over its
arguments: no logging, no network, and no file I/O except
:func:`load_results_scope` (a config read, like
:func:`presentation.narrative.load_thresholds`). DataFrames arrive as
arguments; the driver loads the tables and passes them in. The only
imports are the standard library, ``pandas``, ``utils.config`` /
``utils.asof`` / ``utils.series_paths``, and sibling presentation
modules (:mod:`presentation.contract`, :mod:`presentation.derived`,
:mod:`presentation.forecast_log`, :mod:`presentation.reshape`).

**Design decisions (do not silently change).**

- **D1.** Orientation: A and B follow the forecast's
  ``fixture.team_a.id`` / ``fixture.team_b.id`` when a forecast is
  used, otherwise ``team1_id`` / ``team2_id`` from the matches table.
  Every oriented quantity (series score, map scores, outcome labels,
  winner flags) uses that A/B.
- **D2.** A completed match with no usable forecast is still exported,
  with ``forecast = None``, ``comparison = None`` and a
  ``no_forecast_reason`` drawn from :data:`NO_FORECAST_REASONS`; it is
  never dropped.
- **D3.** Acting teams on actual veto steps are resolved from vlr.gg
  abbreviations through the ``abbreviation_to_id`` mapping passed in
  by the caller (never imported here). A tag mapping to a team outside
  the match is ignored; when exactly one of two tags resolves, the
  other is deduced to the remaining team; anything unresolved keeps
  ``team = None`` / ``team_name = None`` with its raw tag. Decider
  steps always carry all three as ``None``.
- **D4.** Overtime uses ``min(a_score, b_score) >= 12``; tied map rows
  are skipped; a malformed veto (non-contiguous step indices or an
  unknown action) becomes ``None`` rather than dropping the record.
- **D23 (P35).** Veto comparison is stage-aligned. A veto is compared
  in stages of two consecutive steps (``VETO_STAGE_SIZE``); the decider
  stands alone and is never part of a stage. When the predicted acting
  teams of a stage are the reverse of the actual stage's, the two
  predicted steps are swapped so each row lines up with the team that
  actually acted (a stage where one team acts twice, such as the Grand
  Final advantage bans, is never swapped). ``veto_step_matches`` is the
  unchanged single-step rule applied to those aligned rows,
  ``actual_veto_rank`` tests each ``top_vetos`` entry after the same
  stage alignment, and the frozen ``forecast.top_vetos`` order is left
  untouched.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import pandas as pd

from presentation import (
    contract,
    derived,
    events,
    forecast_log,
    levels,
    reshape,
)
from utils import asof, series_paths
from utils.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    normalize_map_name,
)

# The canonical four-way outcome vocabulary, in ordinal order. Defined
# locally because presentation/ cannot depend on the label driver; a
# test asserts equality with that driver's OUTCOME_LABELS constant.
OUTCOME_LABELS = ("A-regulation", "A-OT", "B-OT", "B-regulation")

# The no-forecast reason vocabulary (D22), in schema enum order.
NO_FORECAST_REASONS = (
    "no_logged_forecast",
    "no_pre_match_forecast",
    "forecast_teams_mismatch",
    "forecast_best_of_mismatch",
    "forecast_invalid",
)

# The config.json key holding the results scope (D5).
RESULTS_SCOPE_KEY = "results_scope"

# The closed set of veto actions a valid actual veto step may carry.
VETO_ACTIONS = frozenset({"ban", "pick", "decider"})

# P35: veto stages are pairs of consecutive steps (the decider stands
# alone and is never part of a stage).
VETO_STAGE_SIZE = 2

# The local best_of string -> map-count map (build_completed_fixture).
_BEST_OF_INTS = {"Bo1": 1, "Bo3": 3, "Bo5": 5}


class ForecastInvalidError(ValueError):
    """Raised when a frozen forecast cannot be built or compared (D14).

    Signals that a completed match's forecast-side data is unusable:
    provenance derivation, frozen-fixture field access, the D13
    frozen-``outcome_order`` check, forecast schema validation or
    :func:`compare` failed. The driver catches this, logs a WARNING
    naming the match, and rebuilds the record with
    ``force_no_forecast_reason="forecast_invalid"`` so the actual
    result is still exported. Subclasses :class:`ValueError` so
    existing ``ValueError`` expectations (such as the D13 mismatch)
    keep holding.
    """


def load_results_scope(path=None) -> tuple[str, ...]:
    """Load and strictly validate the ``results_scope`` config section.

    Mirrors :func:`presentation.narrative.load_thresholds`: reads
    ``path`` (or :data:`utils.config.DEFAULT_CONFIG_PATH` when
    ``None``) as JSON and requires the top-level ``results_scope``
    object to carry exactly one key, ``event_names``, whose value is a
    list of non-empty strings. An empty list is allowed (then only
    logged matches are in scope).

    Args:
        path: The config file path; ``None`` means
            :data:`utils.config.DEFAULT_CONFIG_PATH`.

    Returns:
        The validated ``event_names`` tuple.

    Raises:
        ConfigError: If the file is missing, unreadable or invalid
            JSON; if the root is not an object; if ``results_scope`` is
            missing or not an object; if a key is missing or extra; or
            if ``event_names`` is not a list of non-empty strings. Every
            message names the ``results_scope`` key.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(
            f"{RESULTS_SCOPE_KEY} config file not found: {config_path}"
        ) from exc
    except (OSError, ValueError) as exc:
        raise ConfigError(
            f"{RESULTS_SCOPE_KEY} config file unreadable or invalid JSON: "
            f"{config_path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{RESULTS_SCOPE_KEY}: config root must be an object, got "
            f"{type(raw).__name__}"
        )
    section = raw.get(RESULTS_SCOPE_KEY)
    if section is None:
        raise ConfigError(
            f"config missing the {RESULTS_SCOPE_KEY!r} object"
        )
    if not isinstance(section, dict):
        raise ConfigError(
            f"{RESULTS_SCOPE_KEY} must be an object, got "
            f"{type(section).__name__}"
        )
    unknown = set(section) - {"event_names"}
    if unknown:
        raise ConfigError(
            f"unknown {RESULTS_SCOPE_KEY} config key(s): {sorted(unknown)}"
        )
    if "event_names" not in section:
        raise ConfigError(
            f"{RESULTS_SCOPE_KEY} config missing key: 'event_names'"
        )
    event_names = section["event_names"]
    if not isinstance(event_names, list):
        raise ConfigError(
            f"{RESULTS_SCOPE_KEY}.event_names must be a list, got "
            f"{type(event_names).__name__}"
        )
    for entry in event_names:
        if not isinstance(entry, str) or not entry.strip():
            raise ConfigError(
                f"{RESULTS_SCOPE_KEY}.event_names entries must be "
                f"non-empty strings, got {entry!r}"
            )
    return tuple(event_names)


def select_result_match_ids(
    matches_df: pd.DataFrame, log_entries, event_names
) -> list[str]:
    """Select the completed matches in results scope (D5).

    A match is in scope when its ``status`` is ``"completed"`` (the
    status test is skipped when the ``status`` column is absent) and
    either its ``match_id`` has at least one forecast-log entry or its
    ``event_name`` is in ``event_names``. Ids are coerced to strings and
    returned sorted ascending for determinism.

    Args:
        matches_df: The materialised matches table (must carry
            ``match_id`` and ``event_name``; ``status`` is optional).
        log_entries: The parsed forecast-log entries.
        event_names: The configured scoped event names (iterable of
            strings).

    Returns:
        The sorted list of in-scope ``match_id`` strings.

    Raises:
        KeyError: If ``matches_df`` lacks ``match_id`` or
            ``event_name`` (from :func:`utils.asof.require_columns`).
    """
    asof.require_columns(
        matches_df, ("match_id", "event_name"), "matches_df"
    )
    logged_ids = {str(entry["match_id"]) for entry in log_entries}
    scope = set(event_names)
    has_status = "status" in matches_df.columns
    selected: set[str] = set()
    for _, row in matches_df.iterrows():
        if has_status:
            status = row["status"]
            if pd.isna(status) or status != "completed":
                continue
        raw_id = row["match_id"]
        if pd.isna(raw_id):
            continue
        match_id = str(raw_id)
        event_name = row["event_name"]
        in_scope_event = (
            not pd.isna(event_name) and event_name in scope
        )
        if match_id in logged_ids or in_scope_event:
            selected.add(match_id)
    return sorted(selected)


def resolve_veto_tags(
    veto_rows: pd.DataFrame,
    team1_id: str,
    team2_id: str,
    abbreviation_to_id: Mapping[str, str],
) -> dict[str, str]:
    """Resolve a match's veto abbreviation tags to team ids (D7).

    Collects the match's distinct non-null tags, maps each through
    ``abbreviation_to_id`` and keeps a mapping only when the mapped id
    is one of the match's two team ids. If exactly two distinct tags
    exist and exactly one resolved, the other tag is deduced to the
    remaining team id.

    Args:
        veto_rows: One match's slice of ``veto_actions.parquet``
            (carries a ``team`` column when non-empty).
        team1_id: The match's ``team1_id`` string.
        team2_id: The match's ``team2_id`` string.
        abbreviation_to_id: The vlr.gg abbreviation -> team id map
            passed in by the caller.

    Returns:
        A dict mapping each resolved tag string to its team id; tags
        left unresolved are absent.

    Raises:
        KeyError: If a non-empty ``veto_rows`` lacks the ``team``
            column.
    """
    if len(veto_rows) == 0:
        return {}
    if "team" not in veto_rows.columns:
        raise KeyError(
            "veto_rows is missing required column(s): ['team']"
        )
    team1 = str(team1_id)
    team2 = str(team2_id)
    tags: list[str] = []
    for raw_tag in veto_rows["team"]:
        if pd.isna(raw_tag):
            continue
        tag = str(raw_tag)
        if tag not in tags:
            tags.append(tag)
    allowed = {team1, team2}
    resolved: dict[str, str] = {}
    for tag in tags:
        mapped = abbreviation_to_id.get(tag)
        if mapped in allowed:
            resolved[tag] = str(mapped)
    if len(tags) == 2 and len(resolved) == 1:
        remaining_tag = next(tag for tag in tags if tag not in resolved)
        resolved_team = next(iter(resolved.values()))
        remaining_id = team2 if resolved_team == team1 else team1
        resolved[remaining_tag] = remaining_id
    return resolved


def _outcome_label(a_score: int, b_score: int) -> tuple[str, int]:
    """Return the oriented four-way outcome label and its index.

    Applies the repo's OT rule (``min(a_score, b_score) >= 12``): A
    wins when ``a_score > b_score``, B wins otherwise, and the label is
    the winner side plus ``"-OT"`` or ``"-regulation"``.

    Args:
        a_score: Rounds won by side A.
        b_score: Rounds won by side B (assumed not equal).

    Returns:
        A ``(label, index)`` tuple where ``label`` is in
        :data:`OUTCOME_LABELS` and ``index`` is its 0-based position.

    Raises:
        Nothing.
    """
    overtime = min(a_score, b_score) >= 12
    if a_score > b_score:
        label = "A-OT" if overtime else "A-regulation"
    else:
        label = "B-OT" if overtime else "B-regulation"
    return label, OUTCOME_LABELS.index(label)


def build_result_block(
    match_row: Mapping,
    maps_rows: pd.DataFrame,
    veto_rows: pd.DataFrame,
    team_a_id: str,
    team_names: Mapping[str, str],
    abbreviation_to_id: Mapping[str, str],
) -> contract.Result:
    """Build one completed match's actual result block (D10/D11).

    ``team_a_id`` decides the A/B orientation and must be one of the
    match's two team ids. Maps are sorted by ``map_index``, tied or
    null-score rows are skipped, and labels follow the OT rule. The
    veto is ``None`` when there are no rows or its ``step_index`` set is
    not exactly ``0..n-1`` or any action is outside
    :data:`VETO_ACTIONS`; decider steps carry null team fields, and
    non-decider steps resolve their tag through
    :func:`resolve_veto_tags` (unresolved tags keep the raw tag with
    null team/name). All values are JSON-native Python scalars.

    Args:
        match_row: One matches row as a mapping (carries ``team1_id``,
            ``team2_id``, ``team1_score``, ``team2_score``).
        maps_rows: That match's maps-table slice (possibly empty).
        veto_rows: That match's veto-table slice (possibly empty).
        team_a_id: Which team id is side A (must be ``team1_id`` or
            ``team2_id``).
        team_names: The ``team_id -> display name`` mapping used to
            resolve non-decider veto acting teams.
        abbreviation_to_id: The vlr.gg tag -> team id map passed through
            to :func:`resolve_veto_tags`.

    Returns:
        A :class:`presentation.contract.Result` dict.

    Raises:
        ValueError: If ``team_a_id`` is neither of the match's team
            ids, or a map/series score is not an integer.
        KeyError: If a required match/maps/veto column is missing, or
            a resolved veto team id is absent from ``team_names``.
        presentation.reshape.UnknownTeamError: If a resolved veto team
            id has no display name in ``team_names``.
    """
    team1_id = str(match_row["team1_id"])
    team2_id = str(match_row["team2_id"])
    team_a = str(team_a_id)
    if team_a not in (team1_id, team2_id):
        raise ValueError(
            f"team_a_id {team_a!r} is neither team1_id {team1_id!r} "
            f"nor team2_id {team2_id!r}"
        )
    flip = team1_id != team2_id and team_a == team2_id
    team1_score = int(match_row["team1_score"])
    team2_score = int(match_row["team2_score"])
    if flip:
        a_score = team2_score
        b_score = team1_score
    else:
        a_score = team1_score
        b_score = team2_score
    series_score = [a_score, b_score]
    if a_score > b_score:
        winner = "a"
    elif b_score > a_score:
        winner = "b"
    else:
        winner = None

    maps: list[contract.ResultMap] = []
    if len(maps_rows) > 0:
        asof.require_columns(
            maps_rows,
            ("map_index", "map_name", "team1_score", "team2_score"),
            "maps_rows",
        )
        parsed_maps = []
        for _, row in maps_rows.iterrows():
            raw_a = row["team1_score"]
            raw_b = row["team2_score"]
            if pd.isna(raw_a) or pd.isna(raw_b):
                continue
            map_a = int(raw_b) if flip else int(raw_a)
            map_b = int(raw_a) if flip else int(raw_b)
            if map_a == map_b:
                continue
            parsed_maps.append(
                (int(row["map_index"]), str(row["map_name"]), map_a, map_b)
            )
        parsed_maps.sort(key=lambda item: item[0])
        for map_index, map_name, map_a, map_b in parsed_maps:
            label, index = _outcome_label(map_a, map_b)
            maps.append(
                {
                    "map_index": map_index,
                    "map_name": map_name,
                    "a_score": map_a,
                    "b_score": map_b,
                    "winner": "a" if map_a > map_b else "b",
                    "overtime": min(map_a, map_b) >= 12,
                    "outcome_label": label,
                    "outcome_index": index,
                }
            )
    a_maps_won = sum(1 for m in maps if m["winner"] == "a")
    b_maps_won = sum(1 for m in maps if m["winner"] == "b")
    maps_complete = [a_maps_won, b_maps_won] == series_score

    veto: list[contract.ResultVetoAction] | None
    if len(veto_rows) == 0:
        veto = None
    else:
        asof.require_columns(
            veto_rows,
            ("step_index", "team", "action", "map_name"),
            "veto_rows",
        )
        resolved_tags = resolve_veto_tags(
            veto_rows, team1_id, team2_id, abbreviation_to_id
        )
        raw_steps = list(veto_rows.iterrows())
        steps = sorted(
            raw_steps, key=lambda item: int(item[1]["step_index"])
        )
        indices = [int(row["step_index"]) for _, row in steps]
        actions = [str(row["action"]) for _, row in steps]
        if indices != list(range(len(steps))) or any(
            action not in VETO_ACTIONS for action in actions
        ):
            veto = None
        else:
            veto = []
            for (_, row), step_index, action in zip(
                steps, indices, actions
            ):
                map_name = str(row["map_name"])
                if action == "decider":
                    veto.append(
                        {
                            "step_index": int(step_index),
                            "action": "decider",
                            "map_name": map_name,
                            "team": None,
                            "team_name": None,
                            "team_tag": None,
                        }
                    )
                    continue
                raw_tag = row["team"]
                tag = None if pd.isna(raw_tag) else str(raw_tag)
                team_id = resolved_tags.get(tag) if tag is not None else None
                if team_id is None:
                    team_name = None
                else:
                    team_name = reshape.resolve_team(team_id, team_names)[
                        "name"
                    ]
                veto.append(
                    {
                        "step_index": int(step_index),
                        "action": action,
                        "map_name": map_name,
                        "team": team_id,
                        "team_name": team_name,
                        "team_tag": tag,
                    }
                )
    return {
        "series_score": [int(series_score[0]), int(series_score[1])],
        "winner": winner,
        "veto": veto,
        "maps": maps,
        "maps_complete": bool(maps_complete),
    }


def build_forecast_block(entry: dict) -> contract.Forecast:
    """Build one frozen forecast wire block from a log entry (D3/D13).

    Copies the prediction fields from the entry's frozen ``fixture``
    plus that entry's provenance (derived through
    :func:`presentation.forecast_log.forecast_provenance`), never
    embedding the frozen fixture itself. Emits the v7 provisional keys:
    ``veto_impact`` derived from ``overall``'s ``mean_band_width`` and
    ``data_backing: None``; the artifact's single
    :func:`presentation.levels.apply_display_levels` pass fills the
    final data backing at ``cutoff``.

    Args:
        entry: One parsed forecast-log entry dict.

    Returns:
        A :class:`presentation.contract.Forecast` dict.

    Raises:
        ValueError: If the entry's ``log_schema`` is not understood by
            :func:`presentation.forecast_log.forecast_provenance`, or
            if the frozen fixture's ``mean_band_width`` is not a finite
            non-negative number (propagated from
            :func:`presentation.levels.veto_impact_level`).
        KeyError: If the entry or its frozen fixture lacks a required
            field.
    """
    fixture = entry["fixture"]
    provenance = forecast_log.forecast_provenance(entry)
    return {
        "forecast_kind": provenance["forecast_kind"],
        "cutoff": provenance["cutoff"],
        "logged_at": entry["logged_at"],
        "model_version": entry["model_version"],
        "dataset_version": entry["dataset_version"],
        "bo5_unvalidated": fixture["bo5_unvalidated"],
        "overall": fixture["overall"],
        "top_vetos": fixture["top_vetos"],
        "coverage_mass": fixture["coverage_mass"],
        "map_leverage": fixture["map_leverage"],
        "narrative": fixture["narrative"],
        "data_backing": None,
        "veto_impact": levels.veto_impact_level(
            fixture["overall"]["veto_sensitivity"]["mean_band_width"]
        ),
    }


def align_reference_veto(
    reference: Sequence[Mapping],
    actual: Sequence[Mapping],
) -> tuple[list[dict], list[bool]]:
    """Stage-align a predicted veto against the actual veto (P35, D23).

    Implements the user decision of 2026-12-19: a veto runs in stages
    of two consecutive steps (D1: positions ``(2k, 2k+1)`` with both
    positions inside both sequences; a pair is a stage only if neither
    position is a ``decider`` step in either sequence; the decider and
    any odd trailing position stand alone). Within each stage the two
    predicted steps are swapped iff all four acting teams are non-null,
    the predicted teams differ, the actual teams differ, and the
    predicted pair is the exact reverse of the actual pair (D2). A
    stage where one team acts twice (for example the Grand Final
    advantage bans) is therefore never swapped, and an actual stage
    with an unresolved team (``team is None``) is never swapped either.
    The rule is purely positional within a stage and never looks at
    maps or actions.

    Args:
        reference: The predicted veto steps, ordered by display row;
            each step may be a predicted ``VetoAction`` or a
            ``ResultVetoAction`` mapping (only ``action`` and ``team``
            are read). Never mutated.
        actual: The actual veto steps (``ResultVetoAction`` mappings),
            ordered by display row. Never mutated.

    Returns:
        A ``(aligned, swapped)`` tuple with
        ``len(aligned) == len(swapped) == len(reference)``.
        ``aligned[i]`` is a shallow copy (``dict``) of
        ``reference[i ^ 1]`` when ``swapped[i]`` is true and of
        ``reference[i]`` otherwise; the copies keep their original
        ``step_index``. ``swapped[i]`` is true at both positions of
        each swapped stage and false elsewhere.

    Raises:
        KeyError: If any step in ``reference`` or ``actual`` lacks an
            ``action`` or ``team`` key.
    """
    for step in reference:
        step["action"]
        step["team"]
    for step in actual:
        step["action"]
        step["team"]
    count = len(reference)
    swapped = [False] * count
    for start in range(0, count - 1, VETO_STAGE_SIZE):
        last = start + VETO_STAGE_SIZE - 1
        if last >= len(actual):
            continue
        positions = range(start, start + VETO_STAGE_SIZE)
        if any(
            reference[i]["action"] == "decider"
            or actual[i]["action"] == "decider"
            for i in positions
        ):
            continue
        p0, p1 = reference[start]["team"], reference[last]["team"]
        a0, a1 = actual[start]["team"], actual[last]["team"]
        if (
            p0 is not None
            and p1 is not None
            and a0 is not None
            and a1 is not None
            and p0 != p1
            and a0 != a1
            and (p0, p1) == (a1, a0)
        ):
            swapped[start] = True
            swapped[last] = True
    aligned = [
        dict(reference[i ^ 1] if swapped[i] else reference[i])
        for i in range(count)
    ]
    return aligned, swapped


def _step_matches(actual_step: Mapping, predicted_step: Mapping) -> bool:
    """Apply D8's single-step match rule to aligned rows.

    :func:`compare` applies this rule to the stage-aligned predicted
    steps (D23): after alignment a predicted row belongs to the same
    team as the actual row, so the team check asks whether the right
    team took the right action on the right map in that stage.

    Args:
        actual_step: One ``ResultVetoAction`` wire dict.
        predicted_step: One predicted ``VetoAction``-shaped mapping
            (possibly a copied aligned step).

    Returns:
        True iff the actions are equal, the normalized map names are
        equal, and either the actual ``team`` is ``None`` or it equals
        the predicted step's ``team``.

    Raises:
        KeyError: If either mapping lacks one of the compared keys.
    """
    if actual_step["action"] != predicted_step["action"]:
        return False
    if normalize_map_name(actual_step["map_name"]) != normalize_map_name(
        predicted_step["map_name"]
    ):
        return False
    actual_team = actual_step["team"]
    if actual_team is None:
        return True
    return actual_team == predicted_step["team"]


def _find_per_map(per_map_entries, normalized_name):
    """Find the first per-map entry whose normalized name matches.

    Args:
        per_map_entries: An iterable of wire ``PerMap`` dicts.
        normalized_name: The normalized map name to look for.

    Returns:
        The matching ``PerMap`` dict, or ``None`` when none matches.

    Raises:
        KeyError: If an entry lacks ``map_name``.
    """
    for entry in per_map_entries:
        if normalize_map_name(entry["map_name"]) == normalized_name:
            return entry
    return None


def compare(
    forecast: contract.Forecast,
    result: contract.Result,
    outcome_order: Sequence[Sequence[int]],
) -> contract.Comparison:
    """Compare a frozen forecast against one actual result (D8/D9/D12).

    Veto comparison references ``forecast.top_vetos[0].actions`` (or
    ``forecast.overall.greedy_veto`` when ``top_vetos`` is empty),
    stage-aligns it to the actual veto with
    :func:`align_reference_veto` (D23), and computes the per-step match
    rule on the aligned rows, the step-match count, and the 1-based
    rank of the first ``top_vetos`` entry that matches the actual veto
    on every step after the same stage alignment. The aligned reference
    is returned as ``veto_aligned_actions`` (steps copied verbatim,
    including ``step_index``) and the per-position swap flags as
    ``veto_step_swapped``; both are ``None`` when the actual veto is
    ``None``. The frozen ``forecast.top_vetos`` order is never changed.
    Per-map probabilities look first in
    ``overall.per_map`` (greedy) then in each ``top_vetos`` entry's
    ``per_map`` in rank order (top_veto), recording ``None`` fields when
    no hit is found and copying the matched entry's ``probabilities``,
    ``p_a_wins_map`` and ``n_games_backing`` onto the wire row. The
    series comparison also records ``predicted_score_index``, the index
    of the first maximum of ``series_probabilities``. All series scalars
    follow D12; every nullable value is ``None`` when not computable,
    never zero.

    Args:
        forecast: The :class:`presentation.contract.Forecast` block.
        result: The :class:`presentation.contract.Result` dict.
        outcome_order: The completed fixture's canonical ``outcome_order``
            (a sequence of ``[a_wins, b_wins]`` pairs).

    Returns:
        A :class:`presentation.contract.Comparison` dict.

    Raises:
        KeyError: If a required forecast/result field is missing.
        ValueError: If a map name is not a string (propagated from
            :func:`utils.config.normalize_map_name`).
    """
    order = [list(pair) for pair in outcome_order]
    overall = forecast["overall"]
    series_probs = overall["series_probabilities"]

    # Veto comparison.
    actual_veto = result["veto"]
    top_vetos = forecast["top_vetos"]
    if actual_veto is None:
        veto_reference = None
        veto_step_matches = None
        veto_steps_matched = None
        actual_veto_rank = None
        veto_aligned_actions = None
        veto_step_swapped = None
    else:
        if top_vetos:
            veto_reference = "top_veto"
            reference_actions = top_vetos[0]["actions"]
        else:
            veto_reference = "greedy"
            reference_actions = overall["greedy_veto"]
        veto_aligned_actions, veto_step_swapped = (
            align_reference_veto(reference_actions, actual_veto)
        )
        step_flags: list[bool] = []
        for index, actual_step in enumerate(actual_veto):
            if index >= len(veto_aligned_actions):
                step_flags.append(False)
            else:
                step_flags.append(
                    _step_matches(
                        actual_step, veto_aligned_actions[index]
                    )
                )
        veto_step_matches = step_flags
        veto_steps_matched = int(sum(step_flags))
        actual_veto_rank = None
        for rank_index, entry in enumerate(top_vetos, start=1):
            actions = entry["actions"]
            if len(actions) != len(actual_veto):
                continue
            entry_aligned, _ = align_reference_veto(
                actions, actual_veto
            )
            if all(
                _step_matches(actual_step, predicted_step)
                for actual_step, predicted_step in zip(
                    actual_veto, entry_aligned
                )
            ):
                actual_veto_rank = rank_index
                break

    # Per-map comparison.
    greedy_by_name = {}
    for entry in overall["per_map"]:
        key = normalize_map_name(entry["map_name"])
        greedy_by_name.setdefault(key, entry)
    top_by_name: list[dict] = []
    for ranked in top_vetos:
        mapping = {}
        for entry in ranked["per_map"]:
            key = normalize_map_name(entry["map_name"])
            mapping.setdefault(key, entry)
        top_by_name.append(mapping)

    map_comparisons: list[contract.MapComparison] = []
    for actual_map in result["maps"]:
        normalized = normalize_map_name(actual_map["map_name"])
        source = None
        probabilities_entry = greedy_by_name.get(normalized)
        if probabilities_entry is not None:
            source = "greedy"
        else:
            for mapping in top_by_name:
                hit = mapping.get(normalized)
                if hit is not None:
                    probabilities_entry = hit
                    source = "top_veto"
                    break
        if probabilities_entry is None:
            p_actual_outcome = None
            p_actual_map_winner = None
            map_winner_correct = None
            probabilities = None
            p_a_wins_map_value = None
            n_games_backing = None
        else:
            outcome_index = int(actual_map["outcome_index"])
            p_actual_outcome = float(
                probabilities_entry["probabilities"][outcome_index]
            )
            p_a_wins_map = float(probabilities_entry["p_a_wins_map"])
            if actual_map["winner"] == "a":
                p_actual_map_winner = p_a_wins_map
            else:
                p_actual_map_winner = 1.0 - p_a_wins_map
            if p_a_wins_map == 0.5:
                map_winner_correct = None
            else:
                predicted_a = p_a_wins_map > 0.5
                map_winner_correct = predicted_a == (
                    actual_map["winner"] == "a"
                )
            probabilities = [
                float(v) for v in probabilities_entry["probabilities"]
            ]
            p_a_wins_map_value = p_a_wins_map
            n_games_backing = int(probabilities_entry["n_games_backing"])
        map_comparisons.append(
            {
                "map_index": int(actual_map["map_index"]),
                "map_name": actual_map["map_name"],
                "forecast_source": source,
                "p_actual_outcome": p_actual_outcome,
                "p_actual_map_winner": p_actual_map_winner,
                "map_winner_correct": map_winner_correct,
                "probabilities": probabilities,
                "p_a_wins_map": p_a_wins_map_value,
                "n_games_backing": n_games_backing,
            }
        )
    compared = [
        m["map_winner_correct"]
        for m in map_comparisons
        if m["map_winner_correct"] is not None
    ]

    # Series comparison.
    p_a_wins_series = float(overall["p_a_wins_series"])
    if p_a_wins_series > 0.5:
        predicted_winner = "a"
    elif p_a_wins_series < 0.5:
        predicted_winner = "b"
    else:
        predicted_winner = None
    actual_winner = result["winner"]
    if actual_winner == "a":
        p_actual_winner = p_a_wins_series
    elif actual_winner == "b":
        p_actual_winner = 1.0 - p_a_wins_series
    else:
        p_actual_winner = None
    if predicted_winner is None or actual_winner is None:
        correct_winner = None
    else:
        correct_winner = predicted_winner == actual_winner

    best_index = max(
        range(len(order)), key=lambda i: series_probs[i]
    )
    predicted_series_score = order[best_index]
    series_score = [int(v) for v in result["series_score"]]
    actual_score_index = None
    for index, pair in enumerate(order):
        if pair == series_score:
            actual_score_index = index
            break
    if actual_score_index is None:
        p_actual_series_score = None
        series_score_correct = None
    else:
        p_actual_series_score = float(series_probs[actual_score_index])
        series_score_correct = predicted_series_score == series_score

    return {
        "veto_reference": veto_reference,
        "veto_aligned_actions": veto_aligned_actions,
        "veto_step_swapped": veto_step_swapped,
        "veto_step_matches": veto_step_matches,
        "veto_steps_matched": veto_steps_matched,
        "actual_veto_rank": actual_veto_rank,
        "predicted_winner": predicted_winner,
        "p_actual_winner": p_actual_winner,
        "correct_winner": correct_winner,
        "predicted_series_score": list(predicted_series_score),
        "predicted_score_index": best_index,
        "actual_score_index": actual_score_index,
        "p_actual_series_score": p_actual_series_score,
        "series_score_correct": series_score_correct,
        "maps": map_comparisons,
        "n_maps_compared": len(compared),
        "n_map_winners_correct": int(sum(1 for v in compared if v)),
    }


def build_completed_fixture(
    match_row: Mapping,
    maps_rows: pd.DataFrame,
    veto_rows: pd.DataFrame,
    entries,
    team_names: Mapping[str, str],
    abbreviation_to_id: Mapping[str, str],
    *,
    force_no_forecast_reason: str | None = None,
) -> contract.CompletedFixture:
    """Build one completed-match record (D3/D6/D20/D21).

    Selects the forecast via
    :func:`presentation.forecast_log.result_forecast_for`, applies the
    team-set and ``best_of`` mismatch checks (which decide the A/B
    orientation), then builds the result, forecast and comparison
    blocks. ``force_no_forecast_reason`` (used by the driver's D14
    fallback) skips the forecast entirely and sets that reason. A
    forecast-present record must match the computed canonical
    ``outcome_order`` or a :class:`ValueError` is raised.

    Args:
        match_row: One matches row as a mapping, carrying the match
            columns plus ``scheduled_at_iso`` (computed by the caller
            from the parsed match date).
        maps_rows: That match's maps-table slice (possibly empty).
        veto_rows: That match's veto-table slice (possibly empty).
        entries: The parsed forecast-log entries.
        team_names: The ``team_id -> display name`` mapping.
        abbreviation_to_id: The vlr.gg abbreviation -> team id map.
        force_no_forecast_reason: When not ``None``, skip forecast
            lookup/use and set this as ``no_forecast_reason``.

    The record carries provisional event identity keys
    (``event_id: None`` and the name-derived fallback ``event_key``)
    so per-record validation stays valid before
    :func:`presentation.events.apply_event_index` fills the final
    values.

    Returns:
        A :class:`presentation.contract.CompletedFixture` dict.

    Raises:
        ValueError: If ``best_of`` is unknown, or ``team_a_id`` is not
            one of the match's teams.
        ForecastInvalidError: If a used forecast cannot be selected,
            built, validated or compared, or its frozen
            ``outcome_order`` differs from the computed canonical one.
            Subclasses :class:`ValueError`.
        KeyError: If a required match/maps/veto field is missing.
        presentation.reshape.UnknownTeamError: If a team id has no
            display name in ``team_names``.
    """
    match_id = str(match_row["match_id"])
    team1_id = str(match_row["team1_id"])
    team2_id = str(match_row["team2_id"])
    best_of = match_row["best_of"]
    if best_of not in _BEST_OF_INTS:
        raise ValueError(f"unknown best_of {best_of!r}")
    best_of_int = _BEST_OF_INTS[best_of]

    entry = None
    reason: str | None = None
    if force_no_forecast_reason is not None:
        reason = force_no_forecast_reason
    else:
        try:
            entry, reason = forecast_log.result_forecast_for(
                entries, match_id
            )
            if entry is not None:
                frozen = entry["fixture"]
                frozen_ids = {
                    str(frozen["team_a"]["id"]),
                    str(frozen["team_b"]["id"]),
                }
                match_ids = {team1_id, team2_id}
                if frozen_ids != match_ids:
                    entry = None
                    reason = "forecast_teams_mismatch"
                elif frozen["best_of"] != best_of:
                    entry = None
                    reason = "forecast_best_of_mismatch"
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ForecastInvalidError(
                f"forecast selection for match {match_id!r} failed: "
                f"{exc}"
            ) from exc

    if entry is not None:
        frozen = entry["fixture"]
        team_a_id = str(frozen["team_a"]["id"])
        team_b_id = str(frozen["team_b"]["id"])
    else:
        team_a_id = team1_id
        team_b_id = team2_id

    outcome_order = [
        [int(a), int(b)]
        for a, b in series_paths.series_outcome_order(best_of_int)
    ]
    if entry is not None:
        try:
            frozen_order = [
                [int(a), int(b)]
                for a, b in entry["fixture"]["outcome_order"]
            ]
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ForecastInvalidError(
                f"forecast outcome_order for match {match_id!r} is "
                f"unusable: {exc}"
            ) from exc
        if frozen_order != outcome_order:
            raise ForecastInvalidError(
                f"forecast for match {match_id!r} has outcome_order "
                f"{frozen_order!r} but the canonical order is "
                f"{outcome_order!r}"
            )
    scoreline_labels = list(derived.scoreline_labels(outcome_order))
    result = build_result_block(
        match_row,
        maps_rows,
        veto_rows,
        team_a_id,
        team_names,
        abbreviation_to_id,
    )
    forecast = None
    comparison = None
    if entry is not None:
        try:
            forecast = build_forecast_block(entry)
            contract.validate_forecast(forecast)
            comparison = compare(forecast, result, outcome_order)
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            contract.ValidationError,
        ) as exc:
            raise ForecastInvalidError(
                f"forecast for match {match_id!r} is unusable: {exc}"
            ) from exc
    event_name = str(match_row["event_name"])
    return {
        "match_id": match_id,
        "event": event_name,
        "event_id": None,
        "event_key": events.fallback_event_key(event_name),
        "scheduled_at": str(match_row["scheduled_at_iso"]),
        "best_of": best_of,
        "best_of_int": best_of_int,
        "team_a": reshape.resolve_team(team_a_id, team_names),
        "team_b": reshape.resolve_team(team_b_id, team_names),
        "outcome_order": outcome_order,
        "scoreline_labels": scoreline_labels,
        "status": "completed",
        "result": result,
        "forecast": forecast,
        "no_forecast_reason": (
            None if forecast is not None else reason
        ),
        "comparison": comparison,
    }


def sort_results(records) -> list:
    """Sort completed records newest first, tie-broken by match_id (D20).

    Args:
        records: An iterable of completed-fixture dicts carrying
            ``scheduled_at`` and ``match_id``.

    Returns:
        A new list sorted by parsed ``scheduled_at`` descending, then
        ``match_id`` descending (string compare).

    Raises:
        ValueError: If a record's ``scheduled_at`` is not a valid
            ISO-8601 datetime (propagated from
            :func:`datetime.datetime.fromisoformat`).
        KeyError: If a record lacks ``scheduled_at`` or ``match_id``.
    """
    return sorted(
        records,
        key=lambda record: (
            datetime.fromisoformat(record["scheduled_at"]),
            record["match_id"],
        ),
        reverse=True,
    )
