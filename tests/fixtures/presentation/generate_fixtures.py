"""P7b deterministic generator for the edge-case + dev fixture corpus.

Produces the seven committed presentation artifacts under
``tests/fixtures/presentation/`` — six single-condition edge-case
fixtures (off-season, intervals-absent, zero-backing,
unanimous-favourite, low-coverage, stale ``generated_at``) and one
ordinary dev artifact — by driving the *real* P5 assembly chain that
``drivers/export_predictions.py``'s ``ep.main`` uses:
:func:`drivers.export_predictions.export_fixtures` (the per-fixture
``predict`` → :func:`drivers.export_predictions.build_fixture` loop,
backed by the shared ``_StubPredictor``) → the D12
``intervals_present`` OR → :func:`drivers.export_predictions.build_artifact`
→ :func:`drivers.export_predictions.write_artifact` (schema
validation + the D15 atomic write). Every artifact is therefore
produced through the same code path P5 and P7a exercise, not as a
hand-assembled dict that could silently diverge from what the driver
emits. The fixture *specs* are supplied directly (no ``fixtures.json``
read and no decision-H past-drop), so the off-season state is
represented by an empty spec list.

This is a plain script/CLI (not a pytest module): it is runnable via
``python -m tests.fixtures.presentation.generate_fixtures`` and
importable as a library, but it is **not** re-run at test time — the
corpus test (``tests/test_presentation_fixture_corpus.py``) re-derives
each artifact's defining property from the committed JSON directly, so
drift between this generator and the committed files is caught without
re-running it on every CI invocation. The generator is deterministic:
every input is a fixed literal, so re-running it reproduces the seven
committed files byte-for-byte.

**Dev-artifact provenance (recorded, do not silently change).** The
roadmap's "it costs one export run" framing is deliberately *not*
honoured: ``predict()`` today resolves ``event_stage`` via an exact
``(team_a, team_b, as_of)`` row match, so a real run can export at
most one distinct team pair and the shipped ``fixtures.json`` (four
distinct pairs) would fail three of four fixtures. The dev artifact is
therefore built like P7a's golden-file test — a fixed synthetic
dataset (four distinct team-id pairs, mixed Bo3/Bo5, distinct veto map
sets, non-zero backing, populated intervals on some maps, mid-range
coverage mass, at least one favourite-flipping ranked entry per
fixture) through the real ``export_fixtures``/``build_artifact``/
``write_artifact`` chain — schema-valid, contract-faithful synthetic
display data for Phase B component/design work. Its specific
probabilities are **not** evidence the real model produces sensible
numbers for real teams; that check happens at the "workable local
product" checkpoint after P13a/P13b against a real export. Phase B
must treat the dev artifact's numbers as realistic-shaped display
data only.

**Why one shared output directory ``tests/fixtures/presentation/``**
(plan resolved question 1): ``web/`` does not exist yet (P8 creates
it), and ``tests/fixtures/`` is the repo's one existing "committed
data fixtures" convention. Copying/symlinking these into a ``web/``
layout is explicitly P8's job, not this script's.
"""

import sys
from pathlib import Path

import pandas as pd

from drivers import export_predictions as ep
from drivers import predict
from models.greedy_veto_simulator import SimulatedVetoAction
from presentation import branding, events, forecast_log, metrics, results
from tests._presentation_fixture_builders import (
    _make_per_map,
    _make_ranked_entry,
    _make_result,
    _make_series,
    _make_spec,
    _StubPredictor,
)

# The directory the seven committed artifacts live in (this module's
# own directory).
FIXTURE_DIR = Path(__file__).parent

# The repo's synthetic "current season" is 2026 (the corpus and
# fixtures.json schedule matches in September 2026). Every artifact
# except the stale one stamps its generated_at with the shared run
# time below — the same literal the golden artifact uses — while the
# stale artifact stamps a fixed date ~1.5 years earlier so the corpus
# test's "older than 30 days" assertion is robust against wall-clock
# drift (it only gets staler). Each fixture's scheduled_at is kept
# after its artifact's generated_at so every artifact is one a real
# ep.main run could have produced (decision H would keep it).
RUN_GENERATED_AT = "2026-09-01T00:00:00"
OFF_SEASON_GENERATED_AT = "2026-08-01T00:00:00"
STALE_GENERATED_AT = "2025-02-10T00:00:00"

# The four-knob block every artifact carries (D11). The generator runs
# no CLI, so it pins the production defaults from drivers.predict —
# never re-typed literals — with top_n = DEFAULT_TOP_N = 10 (the
# contract default the unanimous-favourite fixture's ten ranked
# entries are built against).
_KNOBS = {
    "n_samples": predict.DEFAULT_N_SAMPLES,
    "seed": predict.DEFAULT_SEED,
    "ci_level": predict.DEFAULT_CI_LEVEL,
    "top_n": predict.DEFAULT_TOP_N,
}

# model_version/dataset_version follow the golden file's placeholder
# conventions (assumption A3): there is no sidecar in this
# generator/test environment, so model_version is the P5-documented
# "unstamped" soft fallback and dataset_version is "v1".
_MODEL_VERSION = "unstamped"
_DATASET_VERSION = "v1"

# The synthetic name map for the edge-case fixtures (teams "A"/"B",
# the golden-file convention).
_EDGE_TEAM_NAMES = {"A": "Team A", "B": "Team B"}

# The synthetic name map for the dev artifact's eight distinct team
# ids. Neutral display names keep the fixture clearly synthetic (per
# resolved question 3, its numbers are display-shaped, not evidence).
_DEV_TEAM_NAMES = {
    "101": "Team Alpha",
    "102": "Team Bravo",
    "103": "Team Charlie",
    "104": "Team Delta",
    "105": "Team Echo",
    "106": "Team Foxtrot",
    "107": "Team Golf",
    "108": "Team Hotel",
}

# The synthetic in-code branding data for the dev artifact's eight
# teams (P39b/D12). Applied with logo_root=None (so every logo stays
# null and no fake files live under web/public). The four fixture pairs
# are chosen so the committed dev artifact exercises every identity
# case: 101/102 two brand colours with no clash; 103/104 resolved by
# rule 2 (104's secondary); 105/106 rule 4 (106 neutral); 107/108 two
# colourless teams (base + alt). Teams 104 and 108 have null tags.
_DEV_BRANDING_TEAMS = {
    "101": {
        "status": "ok",
        "tag": "T101",
        "logo_path": "logos/101.png",
        "primary": "#ce0037",
        "secondary": None,
    },
    "102": {
        "status": "ok",
        "tag": "T102",
        "logo_path": "logos/102.png",
        "primary": "#1e64ff",
        "secondary": None,
    },
    "103": {
        "status": "ok",
        "tag": "T103",
        "logo_path": "logos/103.png",
        "primary": "#e1ab11",
        "secondary": None,
    },
    "104": {
        "status": "ok",
        "tag": None,
        "logo_path": "logos/104.png",
        "primary": "#eaba00",
        "secondary": "#d70035",
    },
    "105": {
        "status": "ok",
        "tag": "T105",
        "logo_path": "logos/105.png",
        "primary": "#e2012d",
        "secondary": None,
    },
    "106": {
        "status": "ok",
        "tag": "T106",
        "logo_path": "logos/106.png",
        "primary": "#ef1a3a",
        "secondary": None,
    },
    "107": {
        "status": "ok",
        "tag": "T107",
        "logo_path": "logos/107.png",
        "primary": None,
        "secondary": None,
    },
    "108": {
        "status": "ok",
        "tag": None,
        "logo_path": "logos/108.png",
        "primary": None,
        "secondary": None,
    },
}

# The 15-name map pool the veto-sequence builder bans from. Pool order
# is fixed so every generated sequence is deterministic.
_MAP_POOL = (
    "Ascent",
    "Bind",
    "Haven",
    "Lotus",
    "Split",
    "Sunset",
    "Pearl",
    "Abyss",
    "Icebox",
    "Breeze",
    "Fracture",
    "Glitch",
    "Drift",
    "Cove",
    "Square",
)

# The played-map triple for the shared greedy veto (Lotus/Split/
# Sunset — the same play set the shared _make_actions helper uses),
# reused by the ranked listing's top entry so greedy_rank is 1.
_GREEDY_TRIPLE = ("Lotus", "Split", "Sunset")


# Synthetic in-code data-backing histories for the dev artifact (task
# 132, v7). The mapping ignores the cutoff (a dict lookup, no file
# read): 9101's 101/102 are solid, 9102's 103/104 are limited (104 has
# 12 maps), 9103's 105/106 are no_history (105 has zero completed
# maps), and 9104's 107/108 are solid. Result 9201's forecast uses
# 101/102 and is therefore solid too.
_DEV_TEAM_HISTORY = {
    "101": (30, 60),
    "102": (30, 70),
    "103": (10, 12),
    "104": (20, 30),
    "105": (0, 0),
    "106": (25, 40),
    "107": (30, 60),
    "108": (30, 65),
}


def _dev_team_history(team_id, cutoff):
    """Return the synthetic dev data-backing history for one team.

    Args:
        team_id: The queried team id string (one of ``101``-``108``).
        cutoff: The cutoff ISO string (ignored: the dev history is a
            fixed literal mapping so the artifact is deterministic).

    Returns:
        The mapped ``(matches, maps)`` pair.

    Raises:
        KeyError: If ``team_id`` is not in :data:`_DEV_TEAM_HISTORY`.
    """
    return _DEV_TEAM_HISTORY[str(team_id)]


def _make_veto_sequence(pick_a, pick_b, decider, *, team_a_id="A",
                        team_b_id="B"):
    """Build a deterministic 7-step veto sequence for the given maps.

    Mirrors the shared ``_make_actions`` Bo3 shape (ban, ban, pick,
    pick, ban, ban, decider) but lets the caller choose the two picked
    maps and the decider map — so different ranked entries (and
    different fixtures) play distinct map sets and the P4 map-leverage
    table gets non-degenerate rows — and the acting team ids (so the
    dev artifact's veto steps can carry the fixture's own team ids
    rather than the shared builders' literal "A"/"B"). The four bans
    are the first four pool maps not in the played set, in fixed
    ``_MAP_POOL`` order, so a sequence is fully determined by its
    three played maps.

    Args:
        pick_a: The map side A picks at step 2.
        pick_b: The map side B picks at step 3.
        decider: The team-less decider map at step 6.
        team_a_id: The team id acting at A's steps (defaults to the
            shared builders' "A").
        team_b_id: The team id acting at B's steps (defaults to "B").

    Returns:
        A 7-tuple of :class:`SimulatedVetoAction` records in the
        ``ban, ban, pick, pick, ban, ban, decider`` shape with teams
        alternating ``team_a_id``/``team_b_id`` by step parity and
        ``team=None`` on the decider.

    Raises:
        Nothing (the played set is asserted distinct in a comment at
            each call site; a duplicate would only shrink the ban list).
    """
    played = {pick_a, pick_b, decider}
    bans = [name for name in _MAP_POOL if name not in played][:4]
    steps = [
        (0, team_a_id, "ban", bans[0]),
        (1, team_b_id, "ban", bans[1]),
        (2, team_a_id, "pick", pick_a),
        (3, team_b_id, "pick", pick_b),
        (4, team_a_id, "ban", bans[2]),
        (5, team_b_id, "ban", bans[3]),
        (6, None, "decider", decider),
    ]
    return tuple(
        SimulatedVetoAction(index, team, action, map_name)
        for index, team, action, map_name in steps
    )


def _export_artifact(
    entries, team_names, *, generated_at, output_name, metrics=None,
    results=None, branding_doc=None, event_catalog=None,
    team_history=None
):
    """Run the real P5 assembly chain for one artifact and write it.

    Drives the same code path ``ep.main`` uses, minus the CLI: one
    ``_StubPredictor`` returns the canned results in spec order,
    :func:`drivers.export_predictions.export_fixtures` runs the
    per-fixture ``predict`` → ``build_fixture`` loop and ORs the D12
    ``intervals_present`` flag, the artifact is assembled with the
    module-level wire constants (``_KNOBS``/``_MODEL_VERSION``/
    ``_DATASET_VERSION`` and the given ``generated_at``, which also
    serves as the shared as-of string per D8), and
    :func:`drivers.export_predictions.write_artifact` validates it
    against the wire schema and writes it atomically to
    ``FIXTURE_DIR / output_name``.

    Args:
        entries: A list of ``(spec, result)`` pairs — the
            :class:`FixtureSpec` for each fixture in export order and
            the canned ``PredictionResult`` the stub returns for it.
            Empty for the off-season artifact.
        team_names: The ``team_id → display name`` map the export
            loop and the reshaping resolve team ids through (D7
            pre-flight requires every spec/action team id to be a key).
        generated_at: The artifact's ``generated_at`` ISO string (also
            the as-of string passed to every ``predict`` call, D8).
        output_name: The committed JSON filename under ``FIXTURE_DIR``
            (e.g. ``"edge_off_season.json"``).
        metrics: The P21a metrics summary dict to embed, or ``None``
            for the empty ``{}`` default (the six edge fixtures).
        results: The completed-match records to embed, or ``None`` for
            the empty ``[]`` default (every artifact except the dev
            one).
        branding_doc: Optional synthetic team-branding teams mapping.
            When given, the P39b identity pass is applied to both
            fixtures and results with ``logo_root=None`` (so every
            logo is null); ``None`` (the edge files) leaves teams
            unbranded (null tag/logo/color).
        event_catalog: Optional :class:`presentation.events.EventCatalog`
            passed to :func:`drivers.export_predictions.build_artifact`;
            ``None`` (the edge files) resolves no events (all get
            ``n-`` fallback keys).
        team_history: Optional ``(team_id, cutoff) -> (matches, maps)``
            lookup passed to
            :func:`drivers.export_predictions.build_artifact`; ``None``
            (the edge files) ships ``data_backing: null`` on every
            record.

    Returns:
        The written artifact's path (``FIXTURE_DIR / output_name``).

    Raises:
        RuntimeError: If any fixture failed the export loop (a
            generator bug — the canned results are supposed to be
            well-formed, so a failure means the dataset needs fixing,
            not that the artifact should be written thin).
        jsonschema.exceptions.ValidationError: Propagated unchanged
            from :func:`drivers.export_predictions.write_artifact`
            when the assembled artifact fails the wire schema (raised
            before any byte is written, D15).
        OSError: Propagated unchanged from
            :func:`drivers.export_predictions.write_artifact` if the
            file cannot be written.
    """
    stub = _StubPredictor(results=[result for _spec, result in entries])
    specs = [spec for spec, _result in entries]
    fixtures, failures, intervals_present = ep.export_fixtures(
        stub,
        specs,
        team_names,
        as_of_iso=generated_at,
        top_n=predict.DEFAULT_TOP_N,
    )
    if failures:
        raise RuntimeError(
            f"{output_name}: {failures} fixture(s) failed the export "
            "loop; fix the canned results"
        )
    if branding_doc is not None:
        identities = branding.build_identities(
            branding_doc, {}, logo_root=None
        )
        result_list = list(results) if results is not None else []
        fixtures, result_list, _stats = branding.apply_identities(
            fixtures, result_list, identities
        )
        results = result_list
    artifact = ep.build_artifact(
        fixtures,
        generated_at=generated_at,
        model_version=_MODEL_VERSION,
        dataset_version=_DATASET_VERSION,
        knobs=dict(_KNOBS),
        intervals_present=intervals_present,
        metrics=metrics,
        results=results,
        event_catalog=event_catalog,
        team_history=team_history,
    )
    path = FIXTURE_DIR / output_name
    ep.write_artifact(artifact, path)
    return path


def generate_off_season():
    """Generate ``edge_off_season.json``: decision H's empty artifact.

    The off-season state a real run produces when its read fixture
    list contains no non-past fixture: the spec list is empty, so the
    export loop writes a schema-valid artifact whose ``fixtures`` is
    ``[]`` and whose D12 ``intervals_present`` is ``False`` (nothing
    was exported to carry intervals). ``generated_at`` is pinned to
    the inter-stage gap literal ``OFF_SEASON_GENERATED_AT``.

    Args:
        Nothing.

    Returns:
        The written path
        ``tests/fixtures/presentation/edge_off_season.json``.

    Raises:
        RuntimeError / jsonschema.exceptions.ValidationError /
            OSError: Propagated unchanged from
            :func:`_export_artifact`.
    """
    return _export_artifact(
        [],
        _EDGE_TEAM_NAMES,
        generated_at=OFF_SEASON_GENERATED_AT,
        output_name="edge_off_season.json",
    )


def generate_intervals_absent():
    """Generate ``edge_intervals_absent.json``: the D19 null-interval case.

    Every per-map record — the overall result's three played maps and
    each ranked entry's map — is built with ``interval_low``/
    ``interval_high`` left ``None`` (the "bootstrap replicates never
    trained" shape, D19), so
    :func:`drivers.export_predictions.export_fixtures` ORs
    ``intervals_present`` to ``False`` and the wire artifact exposes
    the §4.3 soft-missing case for the frontend. The greedy veto is
    team A's favourite (overall ``p_a_wins_series`` 0.55) with two
    ranked entries, veto probabilities 0.55/0.30.

    Args:
        Nothing.

    Returns:
        The written path
        ``tests/fixtures/presentation/edge_intervals_absent.json``.

    Raises:
        RuntimeError / jsonschema.exceptions.ValidationError /
            OSError: Propagated unchanged from
            :func:`_export_artifact`.
    """
    greedy = _make_veto_sequence(*_GREEDY_TRIPLE)
    overall_per_map = (
        _make_per_map(
            (0.5, 0.125, 0.125, 0.25), map_name="Lotus",
            n_games_backing=11
        ),
        _make_per_map(
            (0.375, 0.125, 0.25, 0.25), map_name="Split",
            n_games_backing=7
        ),
        _make_per_map(
            (0.45, 0.15, 0.2, 0.2), map_name="Sunset",
            n_games_backing=4
        ),
    )
    entry1 = _make_ranked_entry(
        greedy,
        _make_series((0.36, 0.19, 0.14, 0.31), 3),
        veto_probability=0.55,
        per_map=(
            _make_per_map(
                (0.5, 0.125, 0.125, 0.25), map_name="Lotus",
                n_games_backing=11
            ),
        ),
    )
    entry2_seq = _make_veto_sequence("Pearl", "Bind", "Haven")
    entry2 = _make_ranked_entry(
        entry2_seq,
        _make_series((0.33, 0.18, 0.16, 0.33), 3),
        veto_probability=0.30,
        per_map=(
            _make_per_map(
                (0.5, 0.125, 0.125, 0.25), map_name="Pearl",
                n_games_backing=8
            ),
        ),
    )
    result = _make_result(
        predicted_veto=greedy,
        per_map=overall_per_map,
        series=_make_series((0.35, 0.2, 0.15, 0.3), 3),
        top_vetos=(entry1, entry2),
    )
    spec = _make_spec("9201", scheduled_at="2026-09-13T10:00:00")
    return _export_artifact(
        [(spec, result)],
        _EDGE_TEAM_NAMES,
        generated_at=RUN_GENERATED_AT,
        output_name="edge_intervals_absent.json",
    )


def generate_zero_backing():
    """Generate ``edge_zero_backing.json``: the all-zero games-backing case.

    Every per-map record — the overall result's three played maps and
    each ranked entry's map — carries ``n_games_backing == 0`` (the
    weaker side has no as-of history on the map), the edge display
    condition for a team whose every map shows zero backing. The
    fixture is otherwise ordinary: team A favourite (overall
    ``p_a_wins_series`` 0.55), two ranked entries with veto
    probabilities 0.50/0.30, null intervals throughout (so the
    artifact is not also the intervals-absent file's concern —
    the two edge conditions are exercised separately, per the plan's
    assumption that one edge case lives per file).

    Args:
        Nothing.

    Returns:
        The written path
        ``tests/fixtures/presentation/edge_zero_backing.json``.

    Raises:
        RuntimeError / jsonschema.exceptions.ValidationError /
            OSError: Propagated unchanged from
            :func:`_export_artifact`.
    """
    greedy = _make_veto_sequence(*_GREEDY_TRIPLE)
    overall_per_map = (
        _make_per_map(
            (0.5, 0.125, 0.125, 0.25), map_name="Lotus",
            n_games_backing=0
        ),
        _make_per_map(
            (0.375, 0.125, 0.25, 0.25), map_name="Split",
            n_games_backing=0
        ),
        _make_per_map(
            (0.45, 0.15, 0.2, 0.2), map_name="Sunset",
            n_games_backing=0
        ),
    )
    entry1 = _make_ranked_entry(
        greedy,
        _make_series((0.4, 0.2, 0.15, 0.25), 3),
        veto_probability=0.50,
        per_map=(
            _make_per_map(
                (0.5, 0.125, 0.125, 0.25), map_name="Lotus",
                n_games_backing=0
            ),
        ),
    )
    entry2_seq = _make_veto_sequence("Pearl", "Bind", "Haven")
    entry2 = _make_ranked_entry(
        entry2_seq,
        _make_series((0.26, 0.2, 0.2, 0.34), 3),
        veto_probability=0.30,
        per_map=(
            _make_per_map(
                (0.5, 0.125, 0.125, 0.25), map_name="Pearl",
                n_games_backing=0
            ),
        ),
    )
    result = _make_result(
        predicted_veto=greedy,
        per_map=overall_per_map,
        series=_make_series((0.3, 0.25, 0.2, 0.25), 3),
        top_vetos=(entry1, entry2),
    )
    spec = _make_spec("9202", scheduled_at="2026-09-13T10:00:00")
    return _export_artifact(
        [(spec, result)],
        _EDGE_TEAM_NAMES,
        generated_at=RUN_GENERATED_AT,
        output_name="edge_zero_backing.json",
    )


def generate_unanimous_favourite():
    """Generate ``edge_unanimous_favourite.json``: the ten-agreeing case.

    The §13 display edge case: every one of the ten ranked vetoes has
    ``p_a_wins_series`` on the same side of 0.5 as the overall result
    (all A-favoured, so ``favorite_flips`` is ``False`` for all ten —
    no flip badge anywhere in the listing). Ten entries are built to
    match §13's literal "all ten ranked vetos agreeing" reading (top_n
    is the contract default 10). Each entry plays a distinct map set
    so the P4 leverage rows are exercised; veto probabilities are
    descending literals summing to 0.625, and the greedy veto (rank 1)
    plays the shared Lotus/Split/Sunset set.

    Args:
        Nothing.

    Returns:
        The written path
        ``tests/fixtures/presentation/edge_unanimous_favourite.json``.

    Raises:
        RuntimeError / jsonschema.exceptions.ValidationError /
            OSError: Propagated unchanged from
            :func:`_export_artifact`.
    """
    # (veto_probability, Bo3 series vector, played triple). Every
    # series vector's A-win sum (entries 0+1) exceeds 0.5; each triple
    # is a distinct three-map set, distinct within and across rows.
    listing = [
        (0.18, (0.62, 0.13, 0.10, 0.15), ("Lotus", "Split", "Sunset")),
        (0.12, (0.55, 0.15, 0.10, 0.20), ("Pearl", "Bind", "Haven")),
        (0.09, (0.60, 0.10, 0.12, 0.18), ("Ascent", "Icebox", "Breeze")),
        (0.07, (0.50, 0.17, 0.13, 0.20), ("Abyss", "Fracture", "Glitch")),
        (0.05, (0.58, 0.10, 0.12, 0.20), ("Drift", "Cove", "Square")),
        (0.04, (0.45, 0.20, 0.15, 0.20), ("Split", "Haven", "Lotus")),
        (0.03, (0.52, 0.15, 0.13, 0.20), ("Bind", "Ascent", "Pearl")),
        (0.02, (0.48, 0.18, 0.14, 0.20), ("Icebox", "Abyss", "Drift")),
        (0.015, (0.42, 0.20, 0.15, 0.23), ("Breeze", "Fracture", "Cove")),
        (0.01, (0.50, 0.16, 0.14, 0.20), ("Glitch", "Square", "Sunset")),
    ]
    entries = []
    for veto_probability, vector, (pick_a, pick_b, decider) in listing:
        entries.append(
            _make_ranked_entry(
                _make_veto_sequence(pick_a, pick_b, decider),
                _make_series(vector, 3),
                veto_probability=veto_probability,
            )
        )
    greedy = _make_veto_sequence(*_GREEDY_TRIPLE)
    overall_per_map = (
        _make_per_map(
            (0.5, 0.125, 0.125, 0.25), map_name="Lotus",
            n_games_backing=11
        ),
        _make_per_map(
            (0.375, 0.125, 0.25, 0.25), map_name="Split",
            n_games_backing=7
        ),
        _make_per_map(
            (0.45, 0.15, 0.2, 0.2), map_name="Sunset",
            n_games_backing=4
        ),
    )
    result = _make_result(
        predicted_veto=greedy,
        per_map=overall_per_map,
        series=_make_series((0.44, 0.17, 0.15, 0.24), 3),
        top_vetos=tuple(entries),
    )
    spec = _make_spec("9203", scheduled_at="2026-09-13T10:00:00")
    return _export_artifact(
        [(spec, result)],
        _EDGE_TEAM_NAMES,
        generated_at=RUN_GENERATED_AT,
        output_name="edge_unanimous_favourite.json",
    )


def generate_low_coverage():
    """Generate ``edge_low_coverage.json``: the thin top-N listing case.

    The fixture whose ``coverage_mass`` (0.16 — two ranked entries
    with veto probabilities 0.11 and 0.05) falls below the corpus
    test's documented 0.5 low-coverage cutoff, contrasting with the
    golden/dev artifacts' higher masses: the frontend's "how
    representative is this listing" reading of §8. One entry flips
    the favourite (its ``p_a_wins_series`` 0.35 sits on the B side of
    the overall's A-side 0.56), so the file is not accidentally a
    unanimous listing too.

    Args:
        Nothing.

    Returns:
        The written path
        ``tests/fixtures/presentation/edge_low_coverage.json``.

    Raises:
        RuntimeError / jsonschema.exceptions.ValidationError /
            OSError: Propagated unchanged from
            :func:`_export_artifact`.
    """
    greedy = _make_veto_sequence(*_GREEDY_TRIPLE)
    entry1 = _make_ranked_entry(
        greedy,
        _make_series((0.5, 0.15, 0.1, 0.25), 3),
        veto_probability=0.11,
        per_map=(
            _make_per_map(
                (0.5, 0.125, 0.125, 0.25), map_name="Lotus",
                n_games_backing=6
            ),
        ),
    )
    entry2_seq = _make_veto_sequence("Pearl", "Bind", "Haven")
    entry2 = _make_ranked_entry(
        entry2_seq,
        _make_series((0.2, 0.15, 0.15, 0.5), 3),
        veto_probability=0.05,
        per_map=(
            _make_per_map(
                (0.5, 0.125, 0.125, 0.25), map_name="Pearl",
                n_games_backing=3
            ),
        ),
    )
    overall_per_map = (
        _make_per_map(
            (0.5, 0.125, 0.125, 0.25), map_name="Lotus",
            n_games_backing=6
        ),
        _make_per_map(
            (0.375, 0.125, 0.25, 0.25), map_name="Split",
            n_games_backing=3
        ),
    )
    result = _make_result(
        predicted_veto=greedy,
        per_map=overall_per_map,
        series=_make_series((0.4, 0.16, 0.14, 0.3), 3),
        top_vetos=(entry1, entry2),
    )
    spec = _make_spec("9204", scheduled_at="2026-09-13T10:00:00")
    return _export_artifact(
        [(spec, result)],
        _EDGE_TEAM_NAMES,
        generated_at=RUN_GENERATED_AT,
        output_name="edge_low_coverage.json",
    )


def generate_stale_generated_at():
    """Generate ``edge_stale_generated_at.json``: the old-run artifact.

    A perfectly ordinary single Bo3 fixture (team A favourite at 0.56,
    two ranked entries summing to 0.75 coverage mass, non-zero
    backing, one overall per-map record carrying bootstrap interval
    bands so ``intervals_present`` is True) whose only distinguishing
    property is its age: ``generated_at`` is pinned to the fixed
    ``STALE_GENERATED_AT`` literal (2025-02-10, about one full VCT
    season before the corpus's 2026 "now"), far enough in the past
    that the corpus test's "older than 30 days" assertion can never
    flake against wall-clock drift. The fixture is scheduled
    (2025-09-13) after that generated_at, consistent with decision H.

    Args:
        Nothing.

    Returns:
        The written path
        ``tests/fixtures/presentation/edge_stale_generated_at.json``.

    Raises:
        RuntimeError / jsonschema.exceptions.ValidationError /
            OSError: Propagated unchanged from
            :func:`_export_artifact`.
    """
    greedy = _make_veto_sequence(*_GREEDY_TRIPLE)
    overall_per_map = (
        _make_per_map(
            (0.5, 0.125, 0.125, 0.25),
            map_name="Lotus",
            interval_low=(0.375, 0.0, 0.0, 0.125),
            interval_high=(0.625, 0.25, 0.25, 0.375),
            n_games_backing=12,
        ),
        _make_per_map(
            (0.375, 0.125, 0.25, 0.25), map_name="Split",
            n_games_backing=9
        ),
        _make_per_map(
            (0.45, 0.15, 0.2, 0.2), map_name="Sunset",
            n_games_backing=5
        ),
    )
    entry1 = _make_ranked_entry(
        greedy,
        _make_series((0.55, 0.13, 0.12, 0.2), 3),
        veto_probability=0.5,
    )
    entry2_seq = _make_veto_sequence("Pearl", "Bind", "Haven")
    entry2 = _make_ranked_entry(
        entry2_seq,
        _make_series((0.35, 0.17, 0.18, 0.3), 3),
        veto_probability=0.25,
    )
    result = _make_result(
        predicted_veto=greedy,
        per_map=overall_per_map,
        series=_make_series((0.38, 0.18, 0.16, 0.28), 3),
        top_vetos=(entry1, entry2),
    )
    spec = _make_spec("9205", scheduled_at="2025-09-13T10:00:00")
    return _export_artifact(
        [(spec, result)],
        _EDGE_TEAM_NAMES,
        generated_at=STALE_GENERATED_AT,
        output_name="edge_stale_generated_at.json",
    )


def _dev_fixture(match_id, scheduled_at, team_a_id, team_b_id, best_of,
                 best_of_int, overall_series, overall_per_map, listing,
                 event="VCT 2026 EMEA — Stage 3"):
    """Assemble one ordinary dev-artifact fixture from literal inputs.

    Builds a canned ``PredictionResult`` for one dev fixture whose
    greedy veto is the shared Lotus/Split/Sunset sequence carrying the
    fixture's own team ids, whose first ranked entry is that same
    greedy sequence (so ``greedy_rank`` is 1), and whose remaining
    entries come from ``listing``; returns the ``(spec, result)`` pair
    for :func:`_export_artifact`.

    Args:
        match_id: The fixture's match id.
        scheduled_at: The fixture's scheduled-at ISO string.
        team_a_id: The fixture's team A id (also the greedy veto's A
            steps).
        team_b_id: The fixture's team B id (also the greedy veto's B
            steps).
        best_of: The ``"Bo<N>"`` series string.
        best_of_int: The matching map count (``3`` or ``5``).
        overall_series: The ``best_of_int + 1`` probability vector for
            the fixture's overall (M31) series.
        overall_per_map: The overall result's per-map records.
        listing: An iterable of ``(played_maps, series_vector,
            veto_probability, per_map)`` tuples — one ranked entry per
            element, where ``played_maps`` is the entry's
            ``(pick_a, pick_b, decider)`` triple (converted to a veto
            sequence below) and ``per_map`` is empty for entries with
            no per-map records.
        event: The fixture's event display string (defaults to the
            dev Stage 3 event).

    Returns:
        A ``(spec, result)`` pair ready for :func:`_export_artifact`.

    Raises:
        Nothing (all inputs are fixed literals from the dev builder).
    """
    greedy = _make_veto_sequence(
        *_GREEDY_TRIPLE, team_a_id=team_a_id, team_b_id=team_b_id
    )
    entries = []
    for position, (played_maps, vector, veto_probability, per_map) in (
        enumerate(listing)
    ):
        # The first listed entry is the greedy veto itself (built with
        # the same team ids and maps above), so greedy_rank is 1.
        if position == 0:
            sequence = greedy
        else:
            sequence = _make_veto_sequence(
                *played_maps, team_a_id=team_a_id, team_b_id=team_b_id
            )
        entries.append(
            _make_ranked_entry(
                sequence,
                _make_series(vector, best_of_int),
                veto_probability=veto_probability,
                per_map=per_map,
            )
        )
    result = _make_result(
        predicted_veto=greedy,
        per_map=overall_per_map,
        series=_make_series(overall_series, best_of_int),
        top_vetos=tuple(entries),
    )
    spec = _make_spec(
        match_id,
        best_of=best_of,
        best_of_int=best_of_int,
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        scheduled_at=scheduled_at,
        event=event,
    )
    return spec, result


def _dev_results(base_result):
    """Build the dev artifact's two completed-result records.

    One record carries a live frozen forecast whose ``team_a`` is the
    match's team2 (exercising the D6 orientation flip); the other has
    no logged forecast (exercising ``forecast: null`` with
    ``no_logged_forecast``). Both are built through
    :func:`presentation.results.build_completed_fixture` from synthetic
    DataFrames and sorted newest first.

    Args:
        base_result: The dev fixture's canned ``PredictionResult`` used
            to assemble the frozen forecast fixture via
            :func:`drivers.export_predictions.build_fixture`.

    Returns:
        A list of two :class:`presentation.contract.CompletedFixture`
        dicts, newest first.

    Raises:
        Nothing (all inputs are fixed literals).
    """
    scheduled_at = "2026-08-31T10:00:00"
    log_artifact = {
        "generated_at": "2026-08-30T12:00:00",
        "model_version": _MODEL_VERSION,
        "dataset_version": _DATASET_VERSION,
    }
    spec = _make_spec(
        "9201",
        best_of="Bo3",
        best_of_int=3,
        team_a_id="101",
        team_b_id="102",
        scheduled_at=scheduled_at,
        event="VCT 2026 EMEA — Stage 3",
    )
    frozen_fixture = ep.build_fixture(base_result, spec, _DEV_TEAM_NAMES)
    entry = forecast_log.build_entry(log_artifact, frozen_fixture)
    abbreviation_to_id = {"T1": "101", "T2": "102"}
    match_9201 = {
        "match_id": "9201",
        "event_name": "VCT 2026 EMEA — Stage 3",
        "scheduled_at_iso": scheduled_at,
        "team1_id": "102",
        "team2_id": "101",
        "team1_score": 1,
        "team2_score": 2,
        "best_of": "Bo3",
    }
    maps_9201 = pd.DataFrame(
        [
            {
                "map_index": 0,
                "map_name": "Lotus",
                "team1_score": 10,
                "team2_score": 13,
            },
            {
                "map_index": 1,
                "map_name": "Split",
                "team1_score": 14,
                "team2_score": 12,
            },
            {
                "map_index": 2,
                "map_name": "Sunset",
                "team1_score": 9,
                "team2_score": 13,
            },
        ]
    )
    veto_sequence = (
        "ban",
        "ban",
        "pick",
        "pick",
        "ban",
        "ban",
        "decider",
    )
    veto_maps = (
        "Ascent",
        "Icebox",
        "Lotus",
        "Split",
        "Breeze",
        "Pearl",
        "Sunset",
    )
    veto_rows = []
    for index, action in enumerate(veto_sequence):
        if action == "decider":
            tag = None
        else:
            tag = "T1" if index % 2 == 0 else "T2"
        veto_rows.append(
            {
                "step_index": index,
                "team": tag,
                "action": action,
                "map_name": veto_maps[index],
            }
        )
    veto_9201 = pd.DataFrame(veto_rows)
    record_9201 = results.build_completed_fixture(
        match_9201,
        maps_9201,
        veto_9201,
        [entry],
        _DEV_TEAM_NAMES,
        abbreviation_to_id,
    )
    match_9202 = {
        "match_id": "9202",
        "event_name": "VCT 2026 EMEA — Stage 2",
        "scheduled_at_iso": "2026-08-29T15:00:00",
        "team1_id": "103",
        "team2_id": "104",
        "team1_score": 0,
        "team2_score": 2,
        "best_of": "Bo3",
    }
    maps_9202 = pd.DataFrame(
        [
            {
                "map_index": 0,
                "map_name": "Ascent",
                "team1_score": 5,
                "team2_score": 13,
            },
            {
                "map_index": 1,
                "map_name": "Haven",
                "team1_score": 9,
                "team2_score": 13,
            },
        ]
    )
    empty_veto = pd.DataFrame(
        columns=["step_index", "team", "action", "map_name"]
    )
    record_9202 = results.build_completed_fixture(
        match_9202,
        maps_9202,
        empty_veto,
        [entry],
        _DEV_TEAM_NAMES,
        abbreviation_to_id,
    )
    return results.sort_results([record_9201, record_9202])


def dev_metrics_summary():
    """Build the dev artifact's populated P21a ``metrics`` block (D8).

    Authors the summary shape through the real
    :func:`presentation.metrics.build_metrics_summary` from five
    hand-written synthetic reports, so the committed dev artifact carries
    a schema-valid, value-complete metrics object for the methodology
    page's numbered branch. Fixed provenance: ``dataset_version "v1"``,
    ``model_version "unstamped"`` (equal to the dev artifact's own, so no
    mismatch note renders) and ``summarized_at "2026-01-15T00:00:00"``.

    Args:
        Nothing.

    Returns:
        The assembled metrics summary dict.

    Raises:
        KeyError / TypeError / ValueError: Propagated from
            :func:`presentation.metrics.build_metrics_summary` if a
            synthetic report were malformed (a generator bug).
    """
    reports = {
        "eval_report_ordinal_logit_temperature.json": {
            "n_eval": 60,
            "mean_rps": 0.72,
            "mean_log_loss": 1.08,
            "marginal_binary_accuracy": 0.55,
        },
        "eval_report_four_way_baseline.json": {
            "n_eval": 60,
            "mean_rps": 0.73,
            "mean_log_loss": 1.12,
            "marginal_binary_accuracy": 0.53,
        },
        "series_evaluation_report.json": {
            "veto_marginalized_series": {
                "Bo3": {
                    "n_eval": 15,
                    "mean_rps": 0.71,
                    "mean_log_loss": 1.05,
                    "marginal_binary_accuracy": 0.6,
                },
            },
            "flat_series_baseline": {
                "Bo3": {
                    "n_eval": 15,
                    "mean_rps": 0.75,
                    "mean_log_loss": 1.14,
                    "marginal_binary_accuracy": 0.5,
                },
            },
            "n_samples": predict.DEFAULT_N_SAMPLES,
            "seed": predict.DEFAULT_SEED,
        },
        "conditional_logit_ban_evaluation_report.json": {
            "conditional_logit_ban": {
                "n_steps": 60,
                "mean_cross_entropy": 1.6,
                "top1_accuracy": 0.45,
                "top3_accuracy": 0.72,
            },
            "baseline": {
                "mean_cross_entropy": 1.9,
                "top1_accuracy": 0.32,
                "top3_accuracy": 0.60,
            },
        },
        "conditional_logit_pick_evaluation_report.json": {
            "conditional_logit_pick": {
                "n_steps": 30,
                "mean_cross_entropy": 1.5,
                "top1_accuracy": 0.50,
                "top3_accuracy": 0.78,
            },
            "baseline": {
                "mean_cross_entropy": 1.8,
                "top1_accuracy": 0.38,
                "top3_accuracy": 0.66,
            },
        },
    }
    return metrics.build_metrics_summary(
        reports,
        dataset_version=_DATASET_VERSION,
        model_version=_MODEL_VERSION,
        summarized_at="2026-01-15T00:00:00",
    )


def _dev_event_catalog():
    """Build the dev artifact's synthetic in-code event catalog (P41a).

    No file is read: the two dev events are literal registry-style
    :class:`presentation.events.EventMeta` entries merged through
    :func:`presentation.events.build_event_catalog`. Stage 3 resolves
    to id 9301 (regional, emea, 2026, status ``ongoing``) and Stage 2
    to id 9300 (regional, emea, 2026, status ``completed``). The
    Masters Example fixture stays unresolved (``n-`` fallback key)
    with kind/season inferred from its name.

    Returns:
        The synthetic :class:`presentation.events.EventCatalog`.

    Raises:
        Nothing.
    """
    registry = [
        events.EventMeta(
            event_id=9301,
            name="VCT 2026 EMEA — Stage 3",
            kind="regional",
            region="emea",
            season=2026,
            tracked_status="ongoing",
            source="registry",
        ),
        events.EventMeta(
            event_id=9300,
            name="VCT 2026 EMEA — Stage 2",
            kind="regional",
            region="emea",
            season=2026,
            tracked_status="completed",
            source="registry",
        ),
    ]
    return events.build_event_catalog(registry, [])


def generate_dev_artifact():
    """Generate ``dev_artifact.json``: the ordinary four-fixture artifact.

    The synthetic "workable display data" artifact (see the module
    docstring for the recorded deviation from the roadmap's "one real
    export run" framing): four fixtures with **distinct team-id pairs**
    (101/102, 103/104, 105/106, 107/108), a **mix of Bo3 and Bo5**
    (two each), **distinct veto map sets per fixture and per ranked
    entry**, plainly ordinary values — no unanimous listing (each
    fixture has one favourite-flipping ranked entry), no zero-backing
    (every per-map record carries a positive game count), populated
    bootstrap interval bands on at least one overall per-map record
    per fixture (so ``intervals_present`` is True), and mid-range
    coverage mass per fixture (0.63–0.80, above the 0.5 low-coverage
    cutoff). Data backing (v7) uses the synthetic in-code
    :func:`_dev_team_history` so the four fixtures cover all three
    levels (9101 solid, 9102 limited, 9103 no_history, 9104 solid) and
    the forecast-carrying result 9201 is solid; the dev ``mean_band_width``
    is 0.2 everywhere so every fixture is ``veto_impact: high``. Team
    identity (P39b/D12) is applied by the real
    :mod:`presentation.branding` pass from the in-code synthetic
    :data:`_DEV_BRANDING_TEAMS` with ``logo_root=None`` (all logos
    null), so the artifact exercises brand colours, secondary resolution,
    rule-4 neutrals, colourless teams and null tags. The event index
    (P41a/v6) uses a synthetic in-code catalog resolving Stage 3 (current,
    id 9301) and Stage 2 (completed, id 9300, result 9202); fixture 9104
    is the unresolved ``Valorant Masters Example 2026`` (upcoming,
    ``n-`` fallback key, kind/season inferred), and the home window
    falls back to mode ``next``. Produced through the same real
    ``export_fixtures``/``build_artifact``/``write_artifact`` chain as
    every other artifact.

    Args:
        Nothing.

    Returns:
        The written path ``tests/fixtures/presentation/dev_artifact.json``.

    Raises:
        RuntimeError / jsonschema.exceptions.ValidationError /
            OSError: Propagated unchanged from
            :func:`_export_artifact`.
    """
    # Each listing row: (played maps triple, series vector, veto prob,
    # per_map). Bo3 vectors are length 4 (A-win = entries 0+1), Bo5
    # length 6 (A-win = entries 0..2); every fixture's overall series
    # is A-favoured (> 0.5) and its last entry is B-favoured (< 0.5),
    # so favorite_flips is True on at least one entry per fixture.
    entries = [
        _dev_fixture(
            "9101",
            "2026-09-13T10:00:00",
            "101",
            "102",
            "Bo3",
            3,
            (0.38, 0.17, 0.15, 0.30),
            (
                _make_per_map(
                    (0.5, 0.125, 0.125, 0.25),
                    map_name="Lotus",
                    interval_low=(0.375, 0.0, 0.0, 0.125),
                    interval_high=(0.625, 0.25, 0.25, 0.375),
                    n_games_backing=14,
                ),
                _make_per_map(
                    (0.375, 0.125, 0.25, 0.25),
                    map_name="Split",
                    interval_low=(0.25, 0.0, 0.125, 0.125),
                    interval_high=(0.5, 0.25, 0.375, 0.375),
                    n_games_backing=9,
                ),
                _make_per_map(
                    (0.45, 0.15, 0.2, 0.2), map_name="Sunset",
                    n_games_backing=5
                ),
            ),
            [
                (_GREEDY_TRIPLE, (0.40, 0.18, 0.13, 0.29), 0.42, ()),
                (("Pearl", "Bind", "Haven"), (0.55, 0.13, 0.12, 0.20),
                 0.22, ()),
                (("Ascent", "Icebox", "Breeze"), (0.22, 0.13, 0.15, 0.50),
                 0.13, ()),
            ],
        ),
        _dev_fixture(
            "9102",
            "2026-09-13T13:00:00",
            "103",
            "104",
            "Bo5",
            5,
            (0.32, 0.15, 0.12, 0.10, 0.14, 0.17),
            (
                _make_per_map(
                    (0.4, 0.1, 0.1, 0.4), map_name="Lotus",
                    interval_low=(0.25, 0.0, 0.0, 0.25),
                    interval_high=(0.55, 0.25, 0.25, 0.55),
                    n_games_backing=16,
                ),
                _make_per_map(
                    (0.35, 0.15, 0.15, 0.35), map_name="Split",
                    interval_low=(0.2, 0.0, 0.0, 0.2),
                    interval_high=(0.5, 0.3, 0.3, 0.5),
                    n_games_backing=12,
                ),
                _make_per_map(
                    (0.3, 0.2, 0.2, 0.3), map_name="Sunset",
                    interval_low=(0.15, 0.05, 0.05, 0.15),
                    interval_high=(0.45, 0.35, 0.35, 0.45),
                    n_games_backing=8,
                ),
                _make_per_map(
                    (0.45, 0.15, 0.15, 0.25), map_name="Pearl",
                    n_games_backing=6
                ),
                _make_per_map(
                    (0.35, 0.15, 0.2, 0.3), map_name="Bind",
                    n_games_backing=3
                ),
            ),
            [
                (_GREEDY_TRIPLE, (0.33, 0.15, 0.11, 0.10, 0.15,
                 0.16), 0.38, ()),
                (("Abyss", "Fracture", "Glitch"), (0.45, 0.13, 0.10,
                 0.09, 0.11, 0.12), 0.20, ()),
                (("Drift", "Cove", "Square"), (0.10, 0.12, 0.14, 0.18,
                 0.20, 0.26), 0.12, ()),
            ],
        ),
        _dev_fixture(
            "9103",
            "2026-09-14T10:00:00",
            "105",
            "106",
            "Bo3",
            3,
            (0.28, 0.24, 0.20, 0.28),
            (
                _make_per_map(
                    (0.35, 0.15, 0.15, 0.35), map_name="Lotus",
                    interval_low=(0.2, 0.0, 0.0, 0.2),
                    interval_high=(0.5, 0.3, 0.3, 0.5),
                    n_games_backing=10,
                ),
                _make_per_map(
                    (0.3, 0.2, 0.2, 0.3), map_name="Split",
                    n_games_backing=6
                ),
                _make_per_map(
                    (0.45, 0.15, 0.2, 0.2), map_name="Sunset",
                    n_games_backing=2
                ),
            ),
            [
                (_GREEDY_TRIPLE, (0.30, 0.22, 0.20, 0.28), 0.40, ()),
                (("Bind", "Ascent", "Pearl"), (0.50, 0.15, 0.12, 0.23),
                 0.25, ()),
                (("Breeze", "Fracture", "Cove"), (0.15, 0.12, 0.18, 0.55),
                 0.15, ()),
            ],
        ),
        _dev_fixture(
            "9104",
            "2026-09-14T13:00:00",
            "107",
            "108",
            "Bo5",
            5,
            (0.30, 0.14, 0.11, 0.12, 0.15, 0.18),
            (
                _make_per_map(
                    (0.4, 0.1, 0.1, 0.4), map_name="Lotus",
                    interval_low=(0.25, 0.0, 0.0, 0.25),
                    interval_high=(0.55, 0.25, 0.25, 0.55),
                    n_games_backing=13,
                ),
                _make_per_map(
                    (0.35, 0.15, 0.15, 0.35), map_name="Split",
                    interval_low=(0.2, 0.0, 0.0, 0.2),
                    interval_high=(0.5, 0.3, 0.3, 0.5),
                    n_games_backing=9,
                ),
                _make_per_map(
                    (0.45, 0.15, 0.15, 0.25), map_name="Sunset",
                    n_games_backing=5
                ),
                _make_per_map(
                    (0.3, 0.2, 0.2, 0.3), map_name="Pearl",
                    n_games_backing=4
                ),
                _make_per_map(
                    (0.35, 0.15, 0.2, 0.3), map_name="Bind",
                    n_games_backing=2
                ),
            ),
            [
                (_GREEDY_TRIPLE, (0.32, 0.14, 0.10, 0.12, 0.15,
                 0.17), 0.35, ()),
                (("Glitch", "Square", "Lotus"), (0.52, 0.12, 0.10,
                 0.08, 0.09, 0.09), 0.18, ()),
                (("Haven", "Split", "Abyss"), (0.08, 0.12, 0.15, 0.18,
                 0.20, 0.27), 0.10, ()),
            ],
            event="Valorant Masters Example 2026",
        ),
    ]
    return _export_artifact(
        entries,
        _DEV_TEAM_NAMES,
        generated_at=RUN_GENERATED_AT,
        output_name="dev_artifact.json",
        metrics=dev_metrics_summary(),
        results=_dev_results(entries[0][1]),
        branding_doc=_DEV_BRANDING_TEAMS,
        event_catalog=_dev_event_catalog(),
        team_history=_dev_team_history,
    )


# The seven builders in the order their artifacts appear in the corpus
# (six edge cases then the dev artifact).
_BUILDERS = (
    generate_off_season,
    generate_intervals_absent,
    generate_zero_backing,
    generate_unanimous_favourite,
    generate_low_coverage,
    generate_stale_generated_at,
    generate_dev_artifact,
)


def main(argv=None):
    """Generate all seven committed presentation fixture artifacts.

    Runs every builder in :data:`_BUILDERS`, printing each written
    path. Importing this module has no side effects — the generation
    only happens when ``main`` is called (e.g. via ``python -m
    tests.fixtures.presentation.generate_fixtures``), so the corpus
    test can import this module as a library without rewriting files.

    Args:
        argv: Ignored (kept for CLI-parity with the other drivers; the
            script has no flags).

    Returns:
        The list of written artifact paths.

    Raises:
        RuntimeError / jsonschema.exceptions.ValidationError /
            OSError: Propagated unchanged from whichever builder
            raised (see each builder's docstring).
    """
    written = []
    for builder in _BUILDERS:
        path = builder()
        written.append(path)
        print(f"wrote {path}")
    return written


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
