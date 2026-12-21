"""The wire data contract for the presentation artifact (P1).

Defines the *post-reshaping, JSON-native* shape of the artifact the
export driver will eventually write (roadmap P5), as a set of
:class:`typing.TypedDict` wire types mirroring §6 of
``presentation_layer.md`` field-for-field, plus the
:func:`validate_artifact` entry point that validates a candidate
artifact dict against the checked-in JSON Schema
(:data:`presentation/contract.schema.json`).

The contract rules from §6 are encoded mechanically in the schema and
kept in lockstep with the Python side by a drift-guard test
(``tests/test_contract.py``):

- probability-vector order is fixed and never re-sorted (the schema
  fixes per-map vectors to exactly length 4 in ``OUTCOME_LABELS``
  order, but — like §6 itself — deliberately does not *name* that
  order, since a JSON Schema cannot express "this exact vocabulary
  order" and the frontend indexes positionally);
- floats are shipped as JSON numbers, never formatted strings (every
  probability/score field is ``type: "number"``);
- null means "not computed", never zero (``interval_low`` /
  ``interval_high`` / ``greedy_rank`` accept ``null``, and the
  validator never substitutes zeros for it);
- the one structurally teamless action is the decider step:
  ``VetoAction.team`` / ``team_name`` accept ``null`` (the keys stay
  required) because the last remaining map is forced rather than
  chosen, so no team acts (P3's decider-step handling); the schema
  additionally conditions that null on ``action == "decider"`` (a
  draft-07 ``allOf`` of ``if``/``then``/``else``), so a ``ban`` or
  ``pick`` step still requires a string team;
- structurally-constant fields are omitted, not shipped null
  (:class:`RankedVeto` declares neither ``veto_sensitivity`` nor a
  nested ``top_vetos``, and closes ``additionalProperties`` so a
  reshaping bug that accidentally re-includes either fails validation);
- ``series_probabilities`` vectors are exactly ``best_of_int + 1``
  long (2/4/6 for Bo1/Bo3/Bo5) on both the overall result and every
  ranked veto, and ``outcome_order`` is exactly the same length —
  both enforced in the schema by a Fixture-level ``allOf`` of
  ``if``/``then`` clauses keyed on ``best_of_int``;
- ``scoreline_labels`` is exactly parallel to ``outcome_order`` (same
  length) — enforced by :func:`validate_artifact` and
  :func:`validate_completed_fixture` in Python, because draft-07 JSON
  Schema cannot express cross-field length parity;
- the artifact is versioned by the required top-level
  ``contract_version`` (:data:`CONTRACT_VERSION` = 7; the unversioned
  original artifact counts as version 1; v4 adds
  ``veto_aligned_actions`` / ``veto_step_swapped``, v5 adds
  ``Team.tag`` / ``Team.logo`` / ``Team.color``, v6 adds
  ``events``, ``home``, ``Fixture.event_id`` / ``event_key`` /
  ``in_home_window`` and ``CompletedFixture.event_id`` /
  ``event_key``, and v7 adds ``display_levels``,
  ``Fixture.data_backing`` / ``veto_impact`` and
  ``Forecast.data_backing`` / ``veto_impact``), carries upcoming fixtures
  (each tagged ``status: "upcoming"``) and completed results (each
  tagged ``status: "completed"``), and no ``match_id`` may appear more
  than once across both arrays — enforced in Python by
  :func:`validate_artifact`;
- a completed result's ``forecast``, ``comparison`` and
  ``no_forecast_reason`` are null-coupled (forecast is null iff
  comparison is null iff no_forecast_reason is non-null), the
  comparison's ``maps`` parallels ``result.maps`` and its
  ``veto_step_matches`` parallels ``result.veto`` when both are present
  — enforced in Python by :func:`validate_artifact` and
  :func:`validate_completed_fixture`;
- ``events[*].key`` / non-null ``event_id`` are unique and consistent
  with each other, every fixture/result ``event_key`` names an event
  whose ``event_id`` matches the record's, each event's counts and D4
  status invariants match its records, and ``home`` describes a
  consistent selection over the fixtures — enforced in Python by
  :func:`validate_artifact`;
- every ``veto_impact`` equals
  :func:`presentation.levels.veto_impact_level` on its record's
  ``mean_band_width`` using the shipped ``display_levels`` thresholds,
  every non-null ``data_backing`` is internally consistent with its
  side counts and equals
  :func:`presentation.levels.data_backing_level` under the shipped
  ``limited_below_maps``, and the shipped thresholds are ordered —
  enforced in Python by :func:`validate_artifact`.

Module placement (per the Conventions ruling in
``presentation_roadmap.md``): ``presentation/`` is a new top-level DAG
node. This module imports nothing from ``drivers/`` (P1 defines the
wire shape, which is deliberately decoupled from
``drivers/predict.py``'s object-shaped dataclasses — see
``presentation_roadmap.md`` P1's "TypedDict vs dataclass" note), and
nothing from ``features/`` or ``models/``; it depends only on the
standard library, ``jsonschema`` and the stdlib-only sibling
:mod:`presentation.levels` (which imports nothing from
``presentation``, so there is no cycle). Later milestones (P2/P3) are the
ones that import the permitted ``drivers.predict`` surface
(``PredictionResult``, ``PerMapPrediction``, ``SeriesPrediction``,
``VetoSensitivity``, ``RankedVetoPrediction``, ``Predictor``,
``make_predictor``), and
``tests/test_module_boundaries.py`` asserts that edge from this first
commit onward.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypedDict

import jsonschema
from jsonschema.exceptions import ValidationError

from presentation import levels

# The checked-in schema, colocated with this module and resolved
# relative to __file__ so loading never depends on the process CWD.
_SCHEMA_PATH = Path(__file__).with_name("contract.schema.json")

# The current wire contract version (P33/D2). The unversioned original
# artifact counts as version 1; build_artifact always writes this.
CONTRACT_VERSION = 7


class Knobs(TypedDict):
    """The prediction knobs that produced an artifact (self-describing rule).

    Attributes:
        n_samples: Number of ancestral veto draws used by the M31
            overall-series sampling pass.
        seed: The RNG seed used for that sampling pass.
        ci_level: The confidence level used for the bootstrap
            intervals (e.g. ``0.9``).
        top_n: The number of top-ranked veto sequences listed under
            each fixture's ``top_vetos``.
    """

    n_samples: int
    seed: int
    ci_level: float
    top_n: int


class MetricsSummary(TypedDict):
    """Headline evaluation numbers for the methodology page.

    Filled by P21a from the committed ``metrics_summary.json``
    (:mod:`presentation.metrics` maps the raw evaluation reports into
    the v1 shape, with ``per_map``/``series``/``veto`` blocks plus the
    provenance keys). Loosely-typed at P1 (decision D): the JSON Schema
    declares no properties and permits ``additionalProperties``, so any
    object validates and P21b narrows the TypeScript type.
    """


class TeamColor(TypedDict):
    """Per-theme presentation colours for one team (contract v5, P39b).

    Each variant is a lowercase ``#rrggbb`` string clamped so it keeps
    at least 3:1 contrast against the theme's surface envelope
    (``#f2f2f2`` light floor, ``#2a2a2a`` dark ceiling). Team colour is
    a non-text channel only (swatch/bar/marker), never text.

    Attributes:
        light: The colour variant for the light theme.
        dark: The colour variant for the dark theme.
    """

    light: str
    dark: str


class Team(TypedDict):
    """One side of a fixture: stable id, display name and identity (v5).

    Attributes:
        id: The stable ``team_id`` string (the vocabulary
            ``features``/``utils.asof`` consume, e.g. ``"397"``).
        name: The derived display name (resolved by P3).
        tag: The short team tag (e.g. ``"SEN"``), or ``None`` when
            unknown.
        logo: The site path of the self-hosted 64x64 thumbnail
            (``"/logos/<id>.png"``), or ``None`` when no logo is
            available.
        color: The theme-clamped ``{"light", "dark"}`` colour pair, or
            ``None`` when identity was not computed. Team colour is a
            non-text channel only (swatch/bar/marker), never text.
    """

    id: str
    name: str
    tag: str | None
    logo: str | None
    color: TeamColor | None


class VetoAction(TypedDict):
    """One step of a veto sequence (§6).

    Attributes:
        step_index: The 0-based position of this action in the veto
            sequence.
        team: The acting team's stable ``team_id``, or ``None`` for a
            decider step — the last remaining map is forced, not
            chosen, so no team acts. ``None`` is legal *only* for a
            decider step; the schema rejects a null ``team`` on a
            ``ban``/``pick`` step.
        team_name: The acting team's derived display name (resolved by
            P3, but typed here so P5 never has to change the schema),
            or ``None`` alongside ``team`` for a decider step — legal
            only there, never on a ``ban``/``pick`` step.
        action: One of ``"ban"``, ``"pick"`` or ``"decider"``.
        map_name: The chosen map's normalized name.
    """

    step_index: int
    team: str | None
    team_name: str | None
    action: Literal["ban", "pick", "decider"]
    map_name: str


class PerMap(TypedDict):
    """One played map's prediction (§6).

    Attributes:
        map_name: The played map's normalized name.
        probabilities: The four map-outcome probabilities in fixed
            ``OUTCOME_LABELS`` order (A-regulation, A-OT, B-OT,
            B-regulation) — always exactly length 4.
        interval_low: The four lower band endpoints in the same order,
            or ``None`` meaning "not computed" (no bootstrap
            replicates) — never a fabricated ``[0, 0, 0, 0]``.
        interval_high: The four upper band endpoints, or ``None``
            alongside ``interval_low``.
        n_games_backing: ``min(games_a, games_b)`` — the weaker side's
            as-of, map-specific game count.
        p_a_wins_map: Derived — ``probabilities[0] + probabilities[1]``.
        p_overtime: Derived — ``probabilities[1] + probabilities[2]``.
    """

    map_name: str
    probabilities: list[float]
    interval_low: list[float] | None
    interval_high: list[float] | None
    n_games_backing: int
    p_a_wins_map: float
    p_overtime: float


class MapLeverage(TypedDict):
    """One map's veto-leverage attribution (§5.4).

    Attributes:
        map_name: The attributed map's normalized name.
        p_played: Probability-weighted share of the top-N mass in
            which this map is played.
        p_a_given_played: Probability-weighted ``p_a_wins_series``
            among entries that play this map.
        p_a_given_not: Probability-weighted ``p_a_wins_series`` among
            entries that do not play this map.
        swing: ``p_a_given_played - p_a_given_not``.
        flips_favorite: Whether the attributed map flips which side is
            favoured — a within-map comparison: whether
            ``p_a_given_played`` and ``p_a_given_not`` sit on strictly
            opposite sides of ``0.5`` (the against-overall comparison
            is P2's per-entry ``favorite_flips`` on ``RankedVeto``).
        n_vetos_backing: How many top-N entries played this map.
    """

    map_name: str
    p_played: float
    p_a_given_played: float
    p_a_given_not: float
    swing: float
    flips_favorite: bool
    n_vetos_backing: int


class VetoSensitivity(TypedDict):
    """The structural (M37) spread summary across sampled veto sequences.

    Attributes:
        unweighted_band_low: The per-category lower band endpoints
            (length ``best_of + 1``).
        unweighted_band_high: The per-category upper band endpoints.
        band_widths: The per-category ``hi - lo`` widths.
        mean_band_width: The mean of ``band_widths`` — the scalar
            headline "how much does the veto move the series outcome".
        weighted_mean: The per-category weighted means over the M31
            sample rows.
        weighted_variance: The per-category weighted population
            variances about the weighted mean.
    """

    unweighted_band_low: list[float]
    unweighted_band_high: list[float]
    band_widths: list[float]
    mean_band_width: float
    weighted_mean: list[float]
    weighted_variance: list[float]


class OverallResult(TypedDict):
    """The top level of ``predict()``'s result, after §4.5 reshaping.

    Attributes:
        series_probabilities: The ``best_of + 1`` scoreline
            probabilities in ``outcome_order`` order (M31 sampled) —
            length ``best_of_int + 1``, enforced by the schema.
        p_a_wins_series: Derived — the summed probability of every
            scoreline where A wins more maps than B.
        veto_sensitivity: The structural spread summary (a real object
            on the top-level result, never null there).
        per_map: The greedy veto's played maps, in play order.
        greedy_veto: The 7-step greedy veto (not displayed by default).
        greedy_rank: The greedy veto's 1-based rank within the top-N
            listing, or ``None`` when it is not in the displayed
            top-N (or the §2 alternative display is not chosen) —
            ``None`` means "not computed", never a fabricated 0.
    """

    series_probabilities: list[float]
    p_a_wins_series: float
    veto_sensitivity: VetoSensitivity
    per_map: list[PerMap]
    greedy_veto: list[VetoAction]
    greedy_rank: float | None


class RankedVeto(TypedDict):
    """One entry of the top-N exact veto listing (§6).

    Structurally-constant fields are omitted, not shipped null: this
    type deliberately has **no** ``veto_sensitivity`` (always null
    here, G6) and **no** nested ``top_vetos`` (always empty here, G1),
    and the JSON Schema closes ``additionalProperties`` on this object
    so a reshaping bug that re-includes either field fails validation.

    Attributes:
        rank: The 1-based position in the top-N listing (integer >= 1).
        veto_probability: The exact joint probability of this
            enumerated sequence.
        actions: The 7 veto steps in step order (always exactly 7).
        per_map: This veto's played maps, in play order.
        series_probabilities: The exact M30 recursion scoreline
            distribution — length ``best_of_int + 1``, enforced by the
            schema.
        p_a_wins_series: Derived — the summed probability of every
            scoreline where A wins more maps than B.
        favorite_flips: Derived — whether this entry's
            ``p_a_wins_series`` lands on the opposite side of 0.5 from
            the overall ``p_a_wins_series``.
    """

    rank: int
    veto_probability: float
    actions: list[VetoAction]
    per_map: list[PerMap]
    series_probabilities: list[float]
    p_a_wins_series: float
    favorite_flips: bool


class DataBackingSide(TypedDict):
    """One team's prior-completion counts and cold-start flag (v7).

    Attributes:
        matches: Completed matches strictly before the record's
            cutoff.
        maps: Finished maps (non-null winner) strictly before the
            record's cutoff.
        cold_start: True iff ``maps == 0`` (zero completed maps, even
            when the team has completed matches).
    """

    matches: int
    maps: int
    cold_start: bool


class DataBacking(TypedDict):
    """Display-only data-backing level and inputs (contract v7, P43).

    Computed in Python from the identity-keyed dataset tables as of the
    record's cutoff; carries counts and a level only, never a
    timestamp.

    Attributes:
        level: One of ``"solid"``, ``"limited"`` or ``"no_history"``
            from the weaker side's completed-map count.
        team_a: Team A's counts and cold-start flag.
        team_b: Team B's counts and cold-start flag.
        cold_start: True iff either team is a cold start.
    """

    level: Literal["solid", "limited", "no_history"]
    team_a: DataBackingSide
    team_b: DataBackingSide
    cold_start: bool


class DataBackingThresholds(TypedDict):
    """The data-backing thresholds shipped in ``display_levels`` (v7).

    Attributes:
        limited_below_maps: The exclusive upper bound for the
            ``"limited"`` level.
    """

    limited_below_maps: int


class VetoImpactThresholds(TypedDict):
    """The veto-impact thresholds shipped in ``display_levels`` (v7).

    Attributes:
        moderate_from: The inclusive lower bound for ``"moderate"``.
        high_from: The inclusive lower bound for ``"high"``.
    """

    moderate_from: float
    high_from: float


class DisplayLevels(TypedDict):
    """Thresholds both display levels use, shipped by the artifact (v7).

    Attributes:
        data_backing: Data-backing thresholds.
        veto_impact: Veto-impact thresholds.
    """

    data_backing: DataBackingThresholds
    veto_impact: VetoImpactThresholds


class Fixture(TypedDict):
    """One upcoming fixture's self-contained prediction record (§6).

    Attributes:
        match_id: The fixture's match id.
        event: The event display string.
        event_id: The resolved VLR event id, or ``None`` when the
            event name has no catalog entry.
        event_key: The stable event key — ``str(event_id)`` when
            resolved, else the name-derived fallback key.
        in_home_window: Whether the fixture is scheduled within the
            strict 7-day home window relative to ``generated_at``.
        scheduled_at: The fixture's scheduled start time.
        best_of: One of ``"Bo1"``, ``"Bo3"`` or ``"Bo5"``.
        best_of_int: The parsed map count (``1``/``3``/``5``).
        bo5_unvalidated: Derived (§4.6) — whether this is a Bo5
            prediction backed by too few observations to trust.
        team_a: Team A (id + display name).
        team_b: Team B (id + display name).
        outcome_order: The ``best_of + 1`` terminal ``(a_wins,
            b_wins)`` scorelines, hoisted once per fixture (§4.5) —
            length ``best_of_int + 1``, enforced by the schema.
        scoreline_labels: Derived display labels parallel to
            ``outcome_order`` (same length — enforced by
            :func:`validate_artifact`, not expressible in JSON Schema).
        status: Record discriminator; always ``"upcoming"`` for a
            record in ``Artifact.fixtures``.
        overall: The top-level result.
        top_vetos: The top-N ranked veto listing.
        coverage_mass: Derived — the summed ``veto_probability`` over
            the top-N listing.
        map_leverage: The map-leverage attribution table (§5.4).
        narrative: The deterministic template narrative (§10), filled
            by the P20 generator (``presentation/narrative.py``); never
            null.
        data_backing: Display-only data-backing level and counts as of
            ``generated_at``, or ``None`` when not computed (never zero
            history).
        veto_impact: Display-only veto-impact level computed in Python
            from ``overall.veto_sensitivity.mean_band_width`` against
            ``display_levels.veto_impact``.
    """

    match_id: str
    event: str
    event_id: int | None
    event_key: str
    in_home_window: bool
    scheduled_at: str
    best_of: Literal["Bo1", "Bo3", "Bo5"]
    best_of_int: Literal[1, 3, 5]
    bo5_unvalidated: bool
    team_a: Team
    team_b: Team
    outcome_order: list[list[int]]
    scoreline_labels: list[str]
    status: Literal["upcoming"]
    overall: OverallResult
    top_vetos: list[RankedVeto]
    coverage_mass: float
    map_leverage: list[MapLeverage]
    narrative: str
    data_backing: DataBacking | None
    veto_impact: Literal["low", "moderate", "high"]


class ResultVetoAction(TypedDict):
    """One step of the actual veto sequence (P33/D7).

    Unlike :class:`VetoAction`, ``team`` / ``team_name`` / ``team_tag``
    may be ``None`` on any step (an unresolved abbreviation tag, or a
    decider step with no acting team); there is deliberately no
    decider-only null conditional.

    Attributes:
        step_index: The 0-based position in the veto sequence.
        action: One of ``"ban"``, ``"pick"`` or ``"decider"``.
        map_name: The map acted on (raw table value).
        team: The resolved acting team's stable ``team_id``, or
            ``None`` for a decider or an unresolved tag.
        team_name: The resolved acting team's display name, or ``None``
            alongside ``team``.
        team_tag: The raw vlr.gg abbreviation (e.g. ``"FNC"``), or
            ``None`` for a decider step.
    """

    step_index: int
    action: Literal["ban", "pick", "decider"]
    map_name: str
    team: str | None
    team_name: str | None
    team_tag: str | None


class ResultMap(TypedDict):
    """One played map of an actual result, oriented to A/B (P33/D10).

    Attributes:
        map_index: The map's index within the series.
        map_name: The map's name.
        a_score: Rounds won by side A (the fixture's ``team_a``).
        b_score: Rounds won by side B (the fixture's ``team_b``).
        winner: ``"a"`` or ``"b"`` by the larger score.
        overtime: Whether ``min(a_score, b_score) >= 12``.
        outcome_label: One of ``OUTCOME_LABELS`` oriented to A.
        outcome_index: The 0-based index of ``outcome_label`` in
            ``OUTCOME_LABELS``.
    """

    map_index: int
    map_name: str
    a_score: int
    b_score: int
    winner: Literal["a", "b"]
    overtime: bool
    outcome_label: Literal[
        "A-regulation", "A-OT", "B-OT", "B-regulation"
    ]
    outcome_index: int


class Result(TypedDict):
    """Actual result of a completed match, oriented to A/B (P33).

    Attributes:
        series_score: ``[a_maps_won, b_maps_won]`` from the matches
            table, oriented to ``team_a``/``team_b``.
        winner: ``"a"`` or ``"b"`` by the larger series score, or
            ``None`` when the scores are equal.
        veto: The actual veto steps in order, or ``None`` when the
            match has no veto rows or they are malformed.
        maps: The played map rows ordered by ``map_index``; tied
            (unplayed/forfeit placeholder) rows are skipped.
        maps_complete: True iff the map wins counted from ``maps``
            equal ``series_score``.
    """

    series_score: list[int]
    winner: Literal["a", "b"] | None
    veto: list[ResultVetoAction] | None
    maps: list[ResultMap]
    maps_complete: bool


class Forecast(TypedDict):
    """The frozen pre-match forecast block (P33/D3/D13).

    Copies the prediction fields from the forecast-log entry's frozen
    fixture plus that entry's provenance; never embeds the frozen
    fixture itself.

    Attributes:
        forecast_kind: ``"live"`` or ``"retrospective"``.
        cutoff: The forecast's as-of instant (features use only matches
            strictly before it; the model trained on data no later
            than it).
        logged_at: When the entry was appended to the log.
        model_version: The model version of this forecast's own entry
            (never the artifact's top-level ``model_version``).
        dataset_version: The dataset version of this forecast's entry.
        bo5_unvalidated: Copied from the frozen fixture.
        overall: Copied from the frozen fixture.
        top_vetos: Copied from the frozen fixture.
        coverage_mass: Copied from the frozen fixture.
        map_leverage: Copied from the frozen fixture.
        narrative: Copied from the frozen fixture.
        data_backing: Display-only data-backing level and counts as of
            ``cutoff``, or ``None`` when not computed.
        veto_impact: Display-only veto-impact level computed in Python
            from ``overall.veto_sensitivity.mean_band_width`` against
            ``display_levels.veto_impact``.
    """

    forecast_kind: Literal["live", "retrospective"]
    cutoff: str
    logged_at: str
    model_version: str
    dataset_version: str
    bo5_unvalidated: bool
    overall: OverallResult
    top_vetos: list[RankedVeto]
    coverage_mass: float
    map_leverage: list[MapLeverage]
    narrative: str
    data_backing: DataBacking | None
    veto_impact: Literal["low", "moderate", "high"]


class MapComparison(TypedDict):
    """One map's forecast-vs-actual comparison (P33/D9).

    Attributes:
        map_index: The map's index within the series.
        map_name: The map's name.
        forecast_source: ``"greedy"`` (from ``overall.per_map``),
            ``"top_veto"`` (from a ``top_vetos`` entry's ``per_map``),
            or ``None`` (no lookup hit).
        p_actual_outcome: Forecast probability of the actual outcome
            label, or ``None`` when no probabilities were found.
        p_actual_map_winner: Forecast probability that the actual map
            winner won, or ``None`` when no probabilities were found.
        map_winner_correct: Whether the forecast favourite won the map,
            or ``None`` when no probabilities were found or
            ``p_a_wins_map`` is exactly 0.5.
        probabilities: The four ``OUTCOME_LABELS``-order probabilities
            (oriented to team A) of the ``per_map`` entry the comparison
            used, or ``None`` exactly when ``forecast_source`` is
            ``None``.
        p_a_wins_map: That entry's ``p_a_wins_map``, or ``None`` exactly
            when ``forecast_source`` is ``None``.
        n_games_backing: That entry's ``n_games_backing``, or ``None``
            exactly when ``forecast_source`` is ``None``.
    """

    map_index: int
    map_name: str
    forecast_source: Literal["greedy", "top_veto"] | None
    p_actual_outcome: float | None
    p_actual_map_winner: float | None
    map_winner_correct: bool | None
    probabilities: list[float] | None
    p_a_wins_map: float | None
    n_games_backing: int | None


class Comparison(TypedDict):
    """Python-computed forecast-vs-actual comparison (P33/D8/D12).

    Every nullable scalar is ``None`` when not computable, never zero.

    Attributes:
        veto_reference: ``"top_veto"`` (top_vetos[0]) or ``"greedy"``
            (``overall.greedy_veto`` when top_vetos is empty), or
            ``None`` when the actual veto is null.
        veto_aligned_actions: The reference predicted veto with the two
            steps of each stage swapped when their acting teams are
            the reverse of the actual stage's (P35); each step is
            copied verbatim (including ``step_index``), list position
            is the display row, and the value is ``None`` iff the
            actual veto is null.
        veto_step_swapped: Parallel to ``veto_aligned_actions``; true
            at both positions of each swapped stage, false elsewhere,
            and ``None`` iff ``veto_aligned_actions`` is ``None``.
        veto_step_matches: Per-actual-step match flags against the
            stage-aligned reference (``veto_aligned_actions``), or
            ``None`` when the actual veto is null.
        veto_steps_matched: Count of True entries in
            ``veto_step_matches``, or ``None``.
        actual_veto_rank: 1-based rank of the first ``top_vetos`` entry
            matching the actual veto on every step after aligning each
            entry's stages to the actual veto, or ``None``.
        predicted_winner: ``"a"`` if ``p_a_wins_series > 0.5``,
            ``"b"`` if below, ``None`` on an exact 0.5 tie.
        p_actual_winner: Forecast probability of the actual series
            winner, or ``None`` when ``result.winner`` is null.
        correct_winner: Whether ``predicted_winner`` equals the actual
            winner, or ``None`` if either side is null.
        predicted_series_score: The ``outcome_order`` entry with the
            largest ``overall.series_probabilities`` (first wins on a
            tie).
        actual_score_index: Index of the actual series score in
            ``outcome_order``, or ``None`` when it is not present.
        p_actual_series_score: ``overall.series_probabilities`` at
            ``actual_score_index``, or ``None``.
        series_score_correct: Whether ``predicted_series_score``
            equals the actual series score, or ``None`` when
            ``actual_score_index`` is null.
        predicted_score_index: Index of ``predicted_series_score`` in
            ``outcome_order`` (the first maximum of
            ``overall.series_probabilities``).
        maps: Per-map comparison rows, parallel to ``result.maps``.
        n_maps_compared: Number of map comparisons with non-null
            ``map_winner_correct``.
        n_map_winners_correct: How many of those are true.
    """

    veto_reference: Literal["top_veto", "greedy"] | None
    veto_aligned_actions: list[VetoAction] | None
    veto_step_swapped: list[bool] | None
    veto_step_matches: list[bool] | None
    veto_steps_matched: int | None
    actual_veto_rank: int | None
    predicted_winner: Literal["a", "b"] | None
    p_actual_winner: float | None
    correct_winner: bool | None
    predicted_series_score: list[int]
    actual_score_index: int | None
    p_actual_series_score: float | None
    series_score_correct: bool | None
    predicted_score_index: int
    maps: list[MapComparison]
    n_maps_compared: int
    n_map_winners_correct: int


class EventSummary(TypedDict):
    """One event listed in the artifact (contract v6, P41a).

    One entry per event with at least one fixture or result in the
    artifact, ordered current, upcoming, completed.

    Attributes:
        key: Stable event key (``str(event_id)`` when resolved, else
            the name-derived fallback key).
        event_id: Resolved VLR event id, or ``None`` when unresolved.
        name: Catalog name for resolved events, else the normalised
            record event name.
        kind: Event kind from the catalog, else inferred from the name
            (``champions``/``masters``/``regional``), else ``None``.
        region: Event region from the catalog; never inferred.
        season: Event season from the catalog, else the first 20xx
            year token in the name, else ``None``.
        status: ``current``, ``upcoming`` or ``completed``, computed in
            Python relative to ``generated_at`` (D4 rules).
        first_match_at: Original ``scheduled_at`` string of the
            earliest parseable fixture or result, or ``None``.
        last_match_at: Original ``scheduled_at`` string of the latest
            parseable fixture or result (the last known match for a
            current event), or ``None``.
        n_fixtures: Number of fixture records for this event.
        n_results: Number of result records for this event.
    """

    key: str
    event_id: int | None
    name: str
    kind: Literal["regional", "masters", "champions", "other"] | None
    region: (
        Literal["emea", "americas", "pacific", "china", "international"]
        | None
    )
    season: int | None
    status: Literal["current", "upcoming", "completed"]
    first_match_at: str | None
    last_match_at: str | None
    n_fixtures: int
    n_results: int


class HomeWindow(TypedDict):
    """Which fixtures the Home page lists (contract v6, P41a).

    Attributes:
        window_days: Length of the strict home window in days.
        window_start: Start of the strict window (``generated_at``).
        window_end: End of the strict window (``window_start`` plus
            ``window_days``, ISO-8601 seconds).
        mode: ``"window"``, ``"next"`` or ``"empty"``.
        match_ids: Fixture match ids in display order, unique.
    """

    window_days: int
    window_start: str
    window_end: str
    mode: Literal["window", "next", "empty"]
    match_ids: list[str]


class CompletedFixture(TypedDict):
    """One completed match in the results scope (P33).

    Attributes:
        match_id: The match's stable id.
        event: The event display string.
        event_id: The resolved VLR event id, or ``None`` when the
            event name has no catalog entry.
        event_key: The stable event key — ``str(event_id)`` when
            resolved, else the name-derived fallback key.
        scheduled_at: The actual match date (ISO-8601), not the
            forecast's ``scheduled_at``.
        best_of: One of ``"Bo1"``, ``"Bo3"`` or ``"Bo5"``.
        best_of_int: The parsed map count (``1``/``3``/``5``).
        team_a: Team A (orientation used for every oriented field).
        team_b: Team B.
        outcome_order: The ``best_of + 1`` terminal scorelines in
            canonical order.
        scoreline_labels: Derived labels parallel to
            ``outcome_order``.
        status: Record discriminator; always ``"completed"``.
        result: The actual result.
        forecast: The frozen pre-match forecast, or ``None`` when no
            usable forecast exists.
        no_forecast_reason: Why ``forecast`` is null, or ``None`` when
            a forecast is present.
        comparison: The forecast-vs-actual comparison, or ``None`` when
            ``forecast`` is null.
    """

    match_id: str
    event: str
    event_id: int | None
    event_key: str
    scheduled_at: str
    best_of: Literal["Bo1", "Bo3", "Bo5"]
    best_of_int: Literal[1, 3, 5]
    team_a: Team
    team_b: Team
    outcome_order: list[list[int]]
    scoreline_labels: list[str]
    status: Literal["completed"]
    result: Result
    forecast: Forecast | None
    no_forecast_reason: (
        Literal[
            "no_logged_forecast",
            "no_pre_match_forecast",
            "forecast_teams_mismatch",
            "forecast_best_of_mismatch",
            "forecast_invalid",
        ]
        | None
    )
    comparison: Comparison | None


class Artifact(TypedDict):
    """The top-level presentation artifact (§6).

    Attributes:
        contract_version: The wire contract version
            (:data:`CONTRACT_VERSION` = 7; the unversioned original
            artifact counts as version 1).
        generated_at: ISO-8601 export run time (equal to the as-of
            date used for every prediction in the artifact).
        model_version: The git SHA of the training run.
        dataset_version: The dataset version (e.g. ``"v1"``).
        knobs: The prediction knobs that produced the artifact.
        intervals_present: Derived — whether D10's auto-load found
            bootstrap replicates (so the frontend can switch
            presentation wholesale rather than per-field).
        fixtures: The list of upcoming per-fixture prediction records.
        results: The list of completed-match result records (newest
            first), disjoint from ``fixtures``.
        metrics: The headline evaluation numbers (loosely-typed stub
            at P1, populated by P21a).
        events: One summary per event with at least one fixture or
            result in this artifact, in display order (v6).
        home: Which fixtures the Home page lists (v6).
        display_levels: The thresholds both display levels use (v7), so
            the artifact describes itself.
    """

    contract_version: int
    generated_at: str
    model_version: str
    dataset_version: str
    knobs: Knobs
    intervals_present: bool
    fixtures: list[Fixture]
    results: list[CompletedFixture]
    metrics: MetricsSummary
    events: list[EventSummary]
    home: HomeWindow
    display_levels: DisplayLevels


# Maps each wire TypedDict to its JSON-Schema definition name so the
# drift-guard test can cross-check the two field sets mechanically
# rather than by manual review. Kept here (not in the test) so adding a
# wire type updates the check in the same edit that adds the type.
WIRE_TYPE_DEFINITIONS: dict[type, str] = {
    Artifact: "Artifact",
    Fixture: "Fixture",
    Knobs: "Knobs",
    Team: "Team",
    TeamColor: "TeamColor",
    MetricsSummary: "MetricsSummary",
    OverallResult: "OverallResult",
    VetoSensitivity: "VetoSensitivity",
    RankedVeto: "RankedVeto",
    VetoAction: "VetoAction",
    PerMap: "PerMap",
    MapLeverage: "MapLeverage",
    CompletedFixture: "CompletedFixture",
    Result: "Result",
    ResultVetoAction: "ResultVetoAction",
    ResultMap: "ResultMap",
    Forecast: "Forecast",
    Comparison: "Comparison",
    MapComparison: "MapComparison",
    EventSummary: "EventSummary",
    HomeWindow: "HomeWindow",
    DataBackingSide: "DataBackingSide",
    DataBacking: "DataBacking",
    DisplayLevels: "DisplayLevels",
}


@lru_cache(maxsize=1)
def _load_schema_once() -> dict:
    """Read and parse the checked-in JSON Schema exactly once.

    Reads :data:`_SCHEMA_PATH` (``presentation/contract.schema.json``,
    resolved relative to this module's own file so the load never
    depends on the process working directory) and parses it as JSON,
    memoized via :func:`functools.lru_cache` so the file is read and
    parsed only on the first call in the process.

    Returns:
        The raw parsed JSON Schema as a nested ``dict`` (a draft-07
        schema whose root is a ``$ref`` into its own ``definitions``).
        This is the shared cached copy; callers that must not mutate it
        go through :func:`load_schema`, which returns a deep copy.

    Raises:
        FileNotFoundError: If ``contract.schema.json`` is missing next
            to this module — propagated unchanged from the file read.
        json.JSONDecodeError: If ``contract.schema.json`` is not valid
            JSON — propagated unchanged from :func:`json.loads`.
        OSError: If the file exists but cannot be read (e.g. a
            permission error) — propagated unchanged from the read.
    """
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def load_schema() -> dict:
    """Load the checked-in JSON Schema, returning an independent copy.

    Reads and parses the schema once per process (via the cached
    :func:`_load_schema_once`) and returns a :func:`copy.deepcopy` of
    the cached dict, so a caller may freely mutate the returned schema
    (for example, to build a test variant) without corrupting the
    shared copy used by :func:`validate_artifact` or any other caller.

    Returns:
        A fresh deep copy of the parsed JSON Schema as a nested
        ``dict`` (a draft-07 schema whose root is a ``$ref`` into its
        own ``definitions``).

    Raises:
        FileNotFoundError: If ``contract.schema.json`` is missing next
            to this module — propagated unchanged from the file read.
        json.JSONDecodeError: If ``contract.schema.json`` is not valid
            JSON — propagated unchanged from :func:`json.loads`.
        OSError: If the file exists but cannot be read (e.g. a
            permission error) — propagated unchanged from the read.
    """
    return copy.deepcopy(_load_schema_once())


def _check_label_parity(records, kind: str) -> None:
    """Reject any record whose scoreline_labels is not parallel.

    Shared by upcoming fixtures and completed results: draft-07 JSON
    Schema cannot express "array A and array B have the same length",
    so this cross-field parity is checked here in Python after
    :func:`jsonschema.validate` has already confirmed the individual
    fields are well-formed. §6 says the frontend indexes
    ``scoreline_labels`` positionally against the hoisted
    ``outcome_order``, so a length mismatch would silently mislabel
    scorelines.

    Args:
        records: The sequence of fixture or result dicts to check.
        kind: The human-readable record kind used in the error
            message (``"fixture"`` or ``"result"``).

    Returns:
        None when every record's two lists have the same length.

    Raises:
        jsonschema.exceptions.ValidationError: On the first record
            whose ``scoreline_labels`` length differs from its
            ``outcome_order`` length, with a message naming the record
            and the two lengths.
    """
    for record in records:
        labels = record["scoreline_labels"]
        order = record["outcome_order"]
        if len(labels) != len(order):
            raise ValidationError(
                f"scoreline_labels has {len(labels)} entries but "
                f"outcome_order has {len(order)} for {kind} "
                f"{record.get('match_id')!r}; the frontend indexes "
                "them positionally, so they must be the same length"
            )


def _check_scoreline_label_parity(artifact: dict) -> None:
    """Reject any fixture or result with unparallel scoreline labels.

    Applies :func:`_check_label_parity` to both the upcoming
    ``fixtures`` array and the completed ``results`` array.

    Args:
        artifact: An artifact dict that has already passed schema
            validation (so both arrays are present and each record has
            both ``scoreline_labels`` and ``outcome_order``).

    Returns:
        None when every fixture and result has parallel lists.

    Raises:
        jsonschema.exceptions.ValidationError: On the first fixture or
            result whose ``scoreline_labels`` length differs from its
            ``outcome_order`` length.
    """
    _check_label_parity(artifact.get("fixtures", []), "fixture")
    _check_label_parity(artifact.get("results", []), "result")


def _check_unique_match_ids(artifact: dict) -> None:
    """Reject duplicate match ids within or across the two arrays (D15).

    A ``match_id`` may not repeat within ``fixtures``, may not repeat
    within ``results``, and may not appear in both, so the frontend's
    ``/match/<id>/`` route stays unambiguous.

    Args:
        artifact: An artifact dict that has already passed schema
            validation.

    Returns:
        None when every ``match_id`` is unique across both arrays.

    Raises:
        jsonschema.exceptions.ValidationError: On the first duplicate
            ``match_id``, with a message naming the id and where the
            conflict occurred.
    """
    seen: dict[str, str] = {}
    for location, records in (
        ("fixtures", artifact.get("fixtures", [])),
        ("results", artifact.get("results", [])),
    ):
        for record in records:
            match_id = record.get("match_id")
            previous = seen.get(match_id)
            if previous is not None:
                raise ValidationError(
                    f"duplicate match_id {match_id!r}: appears in both "
                    f"{previous} and {location}"
                    if previous != location
                    else f"duplicate match_id {match_id!r} repeats "
                    f"within {location}"
                )
            seen[match_id] = location


def _check_completed_fixture_consistency(record: dict) -> None:
    """Enforce the completed record's Python-only cross-field rules.

    Implements D16 for one record that has already passed schema
    validation:

    - ``forecast is None`` iff ``comparison is None`` iff
      ``no_forecast_reason is not None``;
    - ``len(comparison["maps"]) == len(result["maps"])`` when a
      comparison is present;
    - ``len(comparison["veto_step_matches"]) == len(result["veto"])``
      when both are present (non-null);
    - ``veto_reference``, ``veto_aligned_actions`` and
      ``veto_step_swapped`` are null together;
    - when the aligned veto is non-null (a coupled veto): its reference
      is ``forecast["top_vetos"][0]["actions"]`` for ``"top_veto"``
      (an empty ``top_vetos`` is rejected) or
      ``forecast["overall"]["greedy_veto"]`` for ``"greedy"``;
      ``veto_aligned_actions`` and ``veto_step_swapped`` both have the
      reference's length; every stage pair has equal swap flags, a true
      pair has no ``decider`` step at either reference position, an
      odd trailing position is not swapped, and
      ``veto_aligned_actions[i] == reference[i ^ 1 if
      veto_step_swapped[i] else i]``;
    - for each ``comparison["maps"][i]``, ``forecast_source``,
      ``probabilities``, ``p_a_wins_map`` and ``n_games_backing`` are
      either all ``None`` or all non-``None``;
    - ``0 <= predicted_score_index < len(outcome_order)`` and
      ``outcome_order[predicted_score_index] == predicted_series_score``.

    Args:
        record: One ``CompletedFixture`` dict that has passed schema
            validation.

    Returns:
        None when the record is internally consistent.

    Raises:
        jsonschema.exceptions.ValidationError: On the first violated
            coupling rule, with a message naming the record and the
            mismatched fields (and the ``map_index`` for the per-map
            null-coupling rule).
    """
    match_id = record.get("match_id")
    forecast = record["forecast"]
    comparison = record["comparison"]
    reason = record["no_forecast_reason"]
    if (forecast is None) != (comparison is None) or (
        forecast is None
    ) != (reason is not None):
        raise ValidationError(
            f"completed record {match_id!r}: forecast, comparison and "
            "no_forecast_reason must agree (forecast is null iff "
            "comparison is null iff no_forecast_reason is non-null)"
        )
    if comparison is None:
        return
    result = record["result"]
    if len(comparison["maps"]) != len(result["maps"]):
        raise ValidationError(
            f"completed record {match_id!r}: comparison.maps has "
            f"{len(comparison['maps'])} entries but result.maps has "
            f"{len(result['maps'])}; they must be parallel"
        )
    step_matches = comparison["veto_step_matches"]
    veto = result["veto"]
    if (
        step_matches is not None
        and veto is not None
        and len(step_matches) != len(veto)
    ):
        raise ValidationError(
            f"completed record {match_id!r}: "
            f"comparison.veto_step_matches has {len(step_matches)} "
            f"entries but result.veto has {len(veto)}; they must be "
            "parallel"
        )
    veto_reference = comparison["veto_reference"]
    aligned_actions = comparison["veto_aligned_actions"]
    step_swapped = comparison["veto_step_swapped"]
    if (
        (veto_reference is None) != (aligned_actions is None)
        or (veto_reference is None) != (step_swapped is None)
    ):
        raise ValidationError(
            f"completed record {match_id!r}: veto_reference, "
            "veto_aligned_actions and veto_step_swapped must be null "
            "together (veto_reference is null iff "
            "veto_aligned_actions is null iff veto_step_swapped is "
            "null)"
        )
    if aligned_actions is not None:
        if veto_reference == "top_veto":
            top_vetos = forecast["top_vetos"]
            if not top_vetos:
                raise ValidationError(
                    f"completed record {match_id!r}: veto_reference "
                    "is 'top_veto' but forecast.top_vetos is empty"
                )
            reference_actions = top_vetos[0]["actions"]
        else:
            reference_actions = forecast["overall"]["greedy_veto"]
        n_steps = len(reference_actions)
        if not (
            len(aligned_actions) == len(step_swapped) == n_steps
        ):
            raise ValidationError(
                f"completed record {match_id!r}: "
                "veto_aligned_actions, veto_step_swapped and the "
                "reference veto must have the same length "
                f"({len(aligned_actions)}, {len(step_swapped)}, "
                f"{n_steps})"
            )
        for start in range(0, n_steps - 1, 2):
            if step_swapped[start] != step_swapped[start + 1]:
                raise ValidationError(
                    f"completed record {match_id!r}: "
                    f"veto_step_swapped positions {start} and "
                    f"{start + 1} must share the same flag"
                )
            if step_swapped[start] and any(
                reference_actions[i]["action"] == "decider"
                for i in (start, start + 1)
            ):
                raise ValidationError(
                    f"completed record {match_id!r}: swapped stage "
                    f"positions {start} and {start + 1} contain a "
                    "decider step"
                )
        if n_steps % 2 == 1 and step_swapped[n_steps - 1]:
            raise ValidationError(
                f"completed record {match_id!r}: trailing position "
                f"{n_steps - 1} must not be swapped"
            )
        for index in range(n_steps):
            source = index ^ 1 if step_swapped[index] else index
            if aligned_actions[index] != reference_actions[source]:
                raise ValidationError(
                    f"completed record {match_id!r}: "
                    f"veto_aligned_actions[{index}] does not equal "
                    f"the reference step at position {source}"
                )
    for map_comparison in comparison["maps"]:
        source = map_comparison["forecast_source"]
        probabilities = map_comparison["probabilities"]
        p_a_wins_map = map_comparison["p_a_wins_map"]
        n_games_backing = map_comparison["n_games_backing"]
        flags = (
            source is not None,
            probabilities is not None,
            p_a_wins_map is not None,
            n_games_backing is not None,
        )
        if len(set(flags)) != 1:
            raise ValidationError(
                f"completed record {match_id!r}: map_index "
                f"{map_comparison['map_index']} must have "
                "forecast_source, probabilities, p_a_wins_map and "
                "n_games_backing all null or all non-null"
            )
    score_index = comparison["predicted_score_index"]
    order = record["outcome_order"]
    if not 0 <= score_index < len(order):
        raise ValidationError(
            f"completed record {match_id!r}: predicted_score_index "
            f"{score_index} is out of range for outcome_order of "
            f"length {len(order)}"
        )
    if order[score_index] != comparison["predicted_series_score"]:
        raise ValidationError(
            f"completed record {match_id!r}: "
            f"outcome_order[predicted_score_index] is "
            f"{order[score_index]!r} but predicted_series_score is "
            f"{comparison['predicted_series_score']!r}"
        )


def _check_event_index(artifact: dict) -> None:
    """Enforce the Python-only event and home-window consistency rules.

    Implements the D9 checks for an artifact that has already passed
    schema validation:

    - event keys are unique; non-null event ids are unique; an event's
      ``key`` equals ``str(event_id)`` when ``event_id`` is non-null
      and starts with ``"n-"`` when it is null;
    - every fixture/result ``event_key`` names an event in
      ``events`` and its ``event_id`` equals that event's
      ``event_id``;
    - each event's ``n_fixtures`` / ``n_results`` equal the actual
      record counts, the sum is at least 1, and the D4 status
      invariants hold (``completed`` implies no fixtures and at least
      one result; ``upcoming`` implies no results and at least one
      fixture);
    - ``home.window_start`` equals ``generated_at``;
      ``home.match_ids`` are fixture match ids; mode ``"window"`` iff
      some fixture has ``in_home_window`` true, and then the ids equal
      that in-window set; mode ``"next"`` implies a non-empty id list;
      mode ``"empty"`` implies an empty id list.

    Args:
        artifact: An artifact dict that has already passed schema
            validation.

    Returns:
        None when the event index and home window are consistent.

    Raises:
        jsonschema.exceptions.ValidationError: On the first violated
            rule, with a message naming the offending event or record.
    """
    events = artifact.get("events", [])
    events_by_key: dict[str, dict] = {}
    seen_ids: set[int] = set()
    for event in events:
        key = event["key"]
        event_id = event["event_id"]
        if key in events_by_key:
            raise ValidationError(
                f"duplicate event key {key!r} in events"
            )
        events_by_key[key] = event
        if event_id is not None:
            if event_id in seen_ids:
                raise ValidationError(
                    f"duplicate event_id {event_id!r} in events"
                )
            seen_ids.add(event_id)
            if key != str(event_id):
                raise ValidationError(
                    f"event {key!r} has event_id {event_id!r}; a "
                    "resolved event key must be str(event_id)"
                )
        elif not key.startswith("n-"):
            raise ValidationError(
                f"event key {key!r} has null event_id but does not "
                "start with 'n-'"
            )
    fixture_counts: dict[str, int] = {}
    result_counts: dict[str, int] = {}
    for kind, records, counts in (
        ("fixture", artifact.get("fixtures", []), fixture_counts),
        ("result", artifact.get("results", []), result_counts),
    ):
        for record in records:
            key = record["event_key"]
            event = events_by_key.get(key)
            if event is None:
                raise ValidationError(
                    f"{kind} {record.get('match_id')!r} has event_key "
                    f"{key!r} which is not listed in events"
                )
            if record["event_id"] != event["event_id"]:
                raise ValidationError(
                    f"{kind} {record.get('match_id')!r} has event_id "
                    f"{record['event_id']!r} but event {key!r} has "
                    f"event_id {event['event_id']!r}"
                )
            counts[key] = counts.get(key, 0) + 1
    for key, event in events_by_key.items():
        n_fixtures = event["n_fixtures"]
        n_results = event["n_results"]
        actual_fixtures = fixture_counts.get(key, 0)
        actual_results = result_counts.get(key, 0)
        if (
            n_fixtures != actual_fixtures
            or n_results != actual_results
        ):
            raise ValidationError(
                f"event {key!r} declares n_fixtures={n_fixtures} "
                f"n_results={n_results} but the artifact has "
                f"{actual_fixtures} fixture(s) and "
                f"{actual_results} result(s)"
            )
        if n_fixtures + n_results < 1:
            raise ValidationError(
                f"event {key!r} has no fixtures or results in the "
                "artifact; empty events must not be listed"
            )
        status = event["status"]
        if status == "completed" and not (
            n_fixtures == 0 and n_results >= 1
        ):
            raise ValidationError(
                f"event {key!r} is completed but has "
                f"n_fixtures={n_fixtures} n_results={n_results}; "
                "completed requires no fixtures and >=1 result"
            )
        if status == "upcoming" and not (
            n_results == 0 and n_fixtures >= 1
        ):
            raise ValidationError(
                f"event {key!r} is upcoming but has "
                f"n_fixtures={n_fixtures} n_results={n_results}; "
                "upcoming requires no results and >=1 fixture"
            )
    home = artifact["home"]
    if home["window_start"] != artifact["generated_at"]:
        raise ValidationError(
            f"home.window_start {home['window_start']!r} must equal "
            f"generated_at {artifact['generated_at']!r}"
        )
    fixture_ids = {
        record["match_id"] for record in artifact.get("fixtures", [])
    }
    unknown = [
        match_id
        for match_id in home["match_ids"]
        if match_id not in fixture_ids
    ]
    if unknown:
        raise ValidationError(
            f"home.match_ids references unknown fixture id(s): "
            f"{unknown!r}"
        )
    in_window = {
        record["match_id"]
        for record in artifact.get("fixtures", [])
        if record["in_home_window"]
    }
    mode = home["mode"]
    match_ids = home["match_ids"]
    if (mode == "window") != bool(in_window):
        raise ValidationError(
            f"home.mode is {mode!r} but "
            f"{len(in_window)} fixture(s) have in_home_window true; "
            "mode 'window' must be used exactly when some fixture is "
            "in the strict window"
        )
    if mode == "window" and set(match_ids) != in_window:
        raise ValidationError(
            "home.match_ids must equal the set of fixtures with "
            "in_home_window true when mode is 'window'"
        )
    if mode == "next" and not match_ids:
        raise ValidationError(
            "home.mode 'next' requires a non-empty match_ids list"
        )
    if mode == "empty" and match_ids:
        raise ValidationError(
            "home.mode 'empty' requires an empty match_ids list"
        )


def _check_data_backing(
    backing: dict,
    *,
    location: str,
    limited_below: int,
) -> None:
    """Check one non-null ``DataBacking`` block against its inputs.

    Applies the D8 rules for one fixture or forecast ``data_backing``:
    each side's ``cold_start`` equals ``maps == 0``; ``maps`` is zero
    whenever ``matches`` is zero; the top-level ``cold_start`` is the
    OR of both sides; and ``level`` equals
    :func:`presentation.levels.data_backing_level` over the two map
    counts and the artifact's shipped ``limited_below`` threshold.

    Args:
        backing: The non-null ``DataBacking`` dict to check.
        location: A human-readable record label for error messages.
        limited_below: The ``display_levels.data_backing``
            ``limited_below_maps`` threshold.

    Returns:
        None when the block is consistent.

    Raises:
        jsonschema.exceptions.ValidationError: On the first violated
            rule, with a message naming the record and the mismatch.
    """
    sides = {}
    for side_name in ("team_a", "team_b"):
        side = backing[side_name]
        matches = side["matches"]
        maps = side["maps"]
        cold_start = side["cold_start"]
        if cold_start != (maps == 0):
            raise ValidationError(
                f"{location}: {side_name}.cold_start is "
                f"{cold_start!r} but maps is {maps!r}; cold_start "
                "must equal (maps == 0)"
            )
        if matches == 0 and maps != 0:
            raise ValidationError(
                f"{location}: {side_name} has matches 0 but maps "
                f"{maps!r}; maps must be 0 whenever matches is 0"
            )
        sides[side_name] = side
    expected_cold = (
        sides["team_a"]["cold_start"] or sides["team_b"]["cold_start"]
    )
    if backing["cold_start"] != expected_cold:
        raise ValidationError(
            f"{location}: cold_start is {backing['cold_start']!r} but "
            f"the OR of the sides is {expected_cold!r}"
        )
    try:
        expected_level = levels.data_backing_level(
            sides["team_a"]["maps"],
            sides["team_b"]["maps"],
            limited_below=limited_below,
        )
    except ValueError as exc:
        raise ValidationError(
            f"{location}: data_backing inputs invalid: {exc}"
        ) from exc
    if backing["level"] != expected_level:
        raise ValidationError(
            f"{location}: data_backing.level is {backing['level']!r} "
            f"but the side map counts imply {expected_level!r}"
        )


def _check_display_levels(artifact: dict) -> None:
    """Enforce the D8 display-level consistency rules on an artifact.

    Runs after schema validation: the shipped
    ``display_levels.veto_impact`` thresholds must be ordered
    (``moderate_from < high_from``); every fixture's and every non-null
    result forecast's ``veto_impact`` must equal
    :func:`presentation.levels.veto_impact_level` on its
    ``overall.veto_sensitivity.mean_band_width`` with those thresholds;
    and every non-null ``data_backing`` block (fixtures and forecasts)
    must pass :func:`_check_data_backing`.

    Args:
        artifact: An artifact dict that has already passed schema
            validation.

    Returns:
        None when every display level matches its inputs.

    Raises:
        jsonschema.exceptions.ValidationError: On the first violated
            rule, with a clear message naming the record and the
            mismatched values.
    """
    display = artifact["display_levels"]
    moderate_from = display["veto_impact"]["moderate_from"]
    high_from = display["veto_impact"]["high_from"]
    limited_below = display["data_backing"]["limited_below_maps"]
    if not moderate_from < high_from:
        raise ValidationError(
            "display_levels.veto_impact.moderate_from "
            f"({moderate_from!r}) must be less than high_from "
            f"({high_from!r})"
        )
    records = []
    for fixture in artifact.get("fixtures", []):
        records.append(
            (f"fixture {fixture.get('match_id')!r}", fixture)
        )
    for result in artifact.get("results", []):
        forecast = result.get("forecast")
        if forecast is not None:
            records.append(
                (
                    f"result {result.get('match_id')!r} forecast",
                    forecast,
                )
            )
    for location, container in records:
        mean_width = container["overall"]["veto_sensitivity"][
            "mean_band_width"
        ]
        try:
            expected_impact = levels.veto_impact_level(
                mean_width,
                moderate_from=moderate_from,
                high_from=high_from,
            )
        except ValueError as exc:
            raise ValidationError(
                f"{location}: invalid mean_band_width: {exc}"
            ) from exc
        if container["veto_impact"] != expected_impact:
            raise ValidationError(
                f"{location}: veto_impact is "
                f"{container['veto_impact']!r} but mean_band_width "
                f"{mean_width!r} implies {expected_impact!r}"
            )
        backing = container["data_backing"]
        if backing is not None:
            _check_data_backing(
                backing,
                location=location,
                limited_below=limited_below,
            )


def validate_forecast(forecast: dict) -> None:
    """Validate one frozen Forecast wire block against the schema.

    Validates ``forecast`` against the schema's ``Forecast`` definition
    (the schema's ``definitions`` stay reachable through the root
    document, so a ``$ref`` swap is enough). Used by the result builder
    to reject an unusable frozen forecast *before*
    :func:`presentation.results.compare` consumes it, so a malformed
    frozen forecast degrades to ``forecast_invalid`` instead of
    dropping the result or aborting the export.

    Args:
        forecast: The candidate ``Forecast`` dict to validate.

    Returns:
        None when the forecast block is valid.

    Raises:
        jsonschema.exceptions.ValidationError: On the first schema
            violation.
        jsonschema.exceptions.SchemaError: If the checked-in schema
            itself is malformed.
        FileNotFoundError / json.JSONDecodeError / OSError: If the
            schema file cannot be loaded (propagated from
            :func:`load_schema`).
    """
    schema = load_schema()
    schema["$ref"] = "#/definitions/Forecast"
    jsonschema.validate(forecast, schema)


def validate_completed_fixture(record: dict) -> None:
    """Validate one completed-match record against the wire schema.

    Validates ``record`` against the schema's ``CompletedFixture``
    definition (the schema's ``definitions`` stay reachable through the
    root document, so a ``$ref`` swap is enough), then runs the D16
    consistency check (:func:`_check_completed_fixture_consistency`)
    and the single-record scoreline-label parity check.

    Args:
        record: The candidate ``CompletedFixture`` dict to validate.

    Returns:
        None when the record is valid.

    Raises:
        jsonschema.exceptions.ValidationError: On the first schema
            violation, or from the consistency or label-parity checks.
        jsonschema.exceptions.SchemaError: If the checked-in schema
            itself is malformed.
        FileNotFoundError / json.JSONDecodeError / OSError: If the
            schema file cannot be loaded (propagated from
            :func:`load_schema`).
    """
    schema = load_schema()
    schema["$ref"] = "#/definitions/CompletedFixture"
    jsonschema.validate(record, schema)
    _check_completed_fixture_consistency(record)
    _check_label_parity([record], "result")


def validate_artifact(artifact: dict) -> None:
    """Validate a presentation artifact dict against the wire schema.

    Loads the schema once (via :func:`load_schema`, which returns a
    fresh copy each call), validates ``artifact`` against it with
    :func:`jsonschema.validate`, then applies the Python-only
    cross-field rules in order: scoreline-label parity over both
    fixtures and results (:func:`_check_scoreline_label_parity`),
    match-id uniqueness within and across both arrays
    (:func:`_check_unique_match_ids`), per-result consistency
    (:func:`_check_completed_fixture_consistency`), the event index /
    home window rules (:func:`_check_event_index`), and the display-
    level consistency rules (:func:`_check_display_levels`: ordered
    thresholds, every ``veto_impact`` matching its ``mean_band_width``,
    and every non-null ``data_backing`` matching its side counts and
    the shipped ``limited_below_maps``). Validation is **fail-fast**:
    the first violation raises immediately, and no attempt is made to
    aggregate multiple violations into a report.

    Args:
        artifact: The candidate artifact dict to validate (the
            export driver's assembled ``Artifact`` wire dict).

    Returns:
        None when the artifact is valid.

    Raises:
        jsonschema.exceptions.ValidationError: On the first schema
            violation (e.g. a missing required field, a wrong enum
            value, a probability shipped as a string, a length-!=4
            probability vector, a wrong-length
            ``series_probabilities``, or an unexpected
            ``veto_sensitivity``/``top_vetos`` key on a
            ``RankedVeto``) — propagated unchanged from
            :func:`jsonschema.validate`, so callers get the library's
            descriptive message with the failing path; also raised by
            :func:`_check_scoreline_label_parity`,
            :func:`_check_unique_match_ids`,
            :func:`_check_completed_fixture_consistency`,
            :func:`_check_event_index` or
            :func:`_check_display_levels`.
        jsonschema.exceptions.SchemaError: If the checked-in schema
            itself is malformed (jsonschema validates the schema on
            every call) — propagated unchanged from
            :func:`jsonschema.validate`.
        FileNotFoundError: If the schema file cannot be found on the
            first load — propagated from :func:`load_schema`.
        json.JSONDecodeError: If the schema file is not valid JSON —
            propagated from :func:`load_schema`.
        OSError: If the schema file cannot be read — propagated from
            :func:`load_schema`.
    """
    jsonschema.validate(artifact, load_schema())
    _check_scoreline_label_parity(artifact)
    _check_unique_match_ids(artifact)
    for record in artifact.get("results", []):
        _check_completed_fixture_consistency(record)
    _check_event_index(artifact)
    _check_display_levels(artifact)
