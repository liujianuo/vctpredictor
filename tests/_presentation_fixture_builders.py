"""Shared synthetic builders for the P3/P5/P7 presentation test corpus.

The single home of the stub/synthetic builders that
``tests/test_export_predictions.py`` and ``tests/test_reshape.py``
previously defined at module top (their acknowledged, duplicated
copies), and that the P7b fixture generator
(``tests/fixtures/presentation/generate_fixtures.py``) now also
consumes:

- ``_make_series`` / ``_make_per_map`` / ``_make_actions`` /
  ``_make_veto_sensitivity`` / ``_make_ranked_entry`` /
  ``_make_result`` / ``_team_names`` build synthetic
  ``drivers.predict`` result dataclasses and veto-simulator action
  records directly — no ``Predictor`` and no real data, so pure
  reshaping/derivation tests can construct any fixture shape they
  need;
- ``_make_spec`` builds a synthetic :class:`FixtureSpec`;
  ``_stub_matches_df`` / ``_load_matches_table_stub`` /
  ``_StubPredictor`` stand in for the matches-table loader and the
  ``Predictor`` constructor + ``predict`` call, so the P5 export loop
  runs without real artifacts; and
- ``_write_json`` writes the repo's JSON serialization and
  ``_run_export_main`` drives ``ep.main`` end to end under the two
  stubs (the pattern the golden-file test and the P7b generator build
  on).

Why a shared module (task 065, plan item 2): the two test files'
previous top-of-file copies were acknowledged duplication debt (the
old comment in ``test_export_predictions.py``'s module docstring), and
the P7b fixture generator would otherwise add a *third* copy on top of
them. ``tests/`` is not scanned by ``tests/test_module_boundaries.py``
(the module-boundary DAG covers ``presentation/``, ``utils/``,
``features/``, ``models/`` and ``evaluation/`` only), so
consolidating the call sites here is a test-only refactor with no DAG
consequence. These helpers are non-test helpers (they are not
``test_*`` functions), so they carry full docstrings per the repo
convention.

One documented divergence between the two old copies, resolved here:
the two files' docstrings for the same helper differed slightly (e.g.
``test_reshape.py``'s ``_make_series`` mentioned the D6 outcome-order
mismatch test and its ``_make_ranked_entry`` described the minimal
inner result), while the code bodies were byte-identical. The shared
docstrings below merge those details; behavior is unchanged.
"""

import json
from functools import partial

import pandas as pd

from drivers import export_predictions as ep
from drivers.predict import (
    PerMapPrediction,
    PredictionResult,
    RankedVetoPrediction,
    SeriesPrediction,
    VetoSensitivity,
)
from models.greedy_veto_simulator import SimulatedVetoAction
from utils import series_paths


def _make_series(probabilities, best_of, *, outcome_order=None):
    """Build a synthetic :class:`SeriesPrediction`.

    Args:
        probabilities: The ``best_of + 1`` scoreline probabilities.
        best_of: The parsed map count (``1``/``3``/``5``), used to
            pick the canonical ``outcome_order`` when ``outcome_order``
            is not given.
        outcome_order: An optional explicit ``(a_wins, b_wins)`` pair
            sequence overriding the canonical order (used by the D6
            mismatch test in ``tests/test_reshape.py``).

    Returns:
        A frozen :class:`SeriesPrediction` wrapping the probability
        vector (as a tuple), the canonical or explicit outcome order
        (as a tuple), and ``best_of``.

    Raises:
        ValueError: If ``best_of`` is not a valid odd map count when
            ``outcome_order`` is not supplied — propagated unchanged
            from :func:`utils.series_paths.series_outcome_order` (via
            its :func:`series_win_threshold` guard).
    """
    if outcome_order is None:
        outcome_order = series_paths.series_outcome_order(best_of)
    return SeriesPrediction(
        probabilities=tuple(probabilities),
        outcome_order=tuple(outcome_order),
        best_of=best_of,
    )


def _make_per_map(probabilities, *, map_name="Ascent", interval_low=None,
                  interval_high=None, n_games_backing=0):
    """Build a synthetic :class:`PerMapPrediction`.

    Args:
        probabilities: The four map-outcome probabilities in
            ``OUTCOME_LABELS`` order (A-regulation, A-OT, B-OT,
            B-regulation).
        map_name: The played map's normalized name.
        interval_low: The four lower band endpoints, or ``None``
            meaning "not computed".
        interval_high: The four upper band endpoints, or ``None``
            alongside ``interval_low``.
        n_games_backing: The weaker side's as-of game count.

    Returns:
        A frozen :class:`PerMapPrediction` carrying the given fields.

    Raises:
        Nothing.
    """
    return PerMapPrediction(
        map_name=map_name,
        probabilities=tuple(probabilities),
        interval_low=interval_low,
        interval_high=interval_high,
        n_games_backing=n_games_backing,
    )


def _make_actions(first_map="Ascent"):
    """Build a synthetic 7-step veto sequence ending in a team-less decider.

    Args:
        first_map: The map side A bans at step 0 (varying this yields
            distinct sequences for the greedy-rank and ordering tests).

    Returns:
        A 7-tuple of :class:`SimulatedVetoAction` records in the Bo3
        shape ``ban, ban, pick, pick, ban, ban, decider`` with team
        ids alternating ``"A"``/``"B"`` by step-index parity and
        ``team=None`` on the decider.

    Raises:
        Nothing.
    """
    sequence = ("ban", "ban", "pick", "pick", "ban", "ban", "decider")
    maps = [first_map, "Haven", "Lotus", "Split", "Summit", "Abyss", "Sunset"]
    actions = []
    for index, action in enumerate(sequence):
        if action == "decider":
            team = None
        else:
            team = "A" if index % 2 == 0 else "B"
        actions.append(SimulatedVetoAction(index, team, action, maps[index]))
    return tuple(actions)


def _make_veto_sensitivity(n_outcomes=4):
    """Build a synthetic :class:`VetoSensitivity` record of a given length.

    The six vector fields are sized to ``n_outcomes`` (the ``best_of +
    1`` scoreline length) so a Bo5 fixture's spread summary parallels its
    series-probability vector (task 075 / P15b: the pre-075 builder
    hardcoded the Bo3 length-4 shape, which made the Bo5 fixtures'
    vectors disagree with their length-6 ``series_probabilities`` and
    trip the frontend's "must be parallel to probabilities" guard).

    Each length is a fixed literal table, not a derived formula, so the
    historical Bo3 values stay byte-identical. All three tables obey
    the same invariants: ``low[i] <= weighted_mean[i] <= high[i]`` with
    every value in ``[0, 1]``, every ``band_widths[i] ==
    high[i] - low[i]`` exactly ``0.2``, ``mean_band_width == 0.2``,
    ``sum(weighted_mean) == 1`` and every ``weighted_variance[i] ==
    0.01``.

    Args:
        n_outcomes: The ``best_of + 1`` series length the vectors must
            parallel (``2`` for Bo1, ``4`` for Bo3, ``6`` for Bo5).
            Defaults to ``4``, the historical Bo3 shape, so existing
            callers are unchanged.

    Returns:
        A frozen :class:`VetoSensitivity` whose six vector fields all
        have length ``n_outcomes`` and whose scalar
        ``mean_band_width`` is ``0.2``.

    Raises:
        ValueError: If ``n_outcomes`` is not one of ``2``, ``4`` or
            ``6`` — the only series lengths the shared builders and the
            veto-corpus tests produce (Bo7 is not part of the VCT
            format or this corpus).
    """
    if n_outcomes == 4:
        return VetoSensitivity(
            unweighted_band_low=(0.3, 0.2, 0.1, 0.0),
            unweighted_band_high=(0.5, 0.4, 0.3, 0.2),
            band_widths=(0.2, 0.2, 0.2, 0.2),
            mean_band_width=0.2,
            weighted_mean=(0.4, 0.3, 0.2, 0.1),
            weighted_variance=(0.01, 0.01, 0.01, 0.01),
        )
    if n_outcomes == 6:
        return VetoSensitivity(
            unweighted_band_low=(0.15, 0.1, 0.05, 0.05, 0.05, 0.0),
            unweighted_band_high=(0.35, 0.3, 0.25, 0.25, 0.25, 0.2),
            band_widths=(0.2, 0.2, 0.2, 0.2, 0.2, 0.2),
            mean_band_width=0.2,
            weighted_mean=(0.25, 0.2, 0.15, 0.15, 0.15, 0.1),
            weighted_variance=(0.01, 0.01, 0.01, 0.01, 0.01, 0.01),
        )
    if n_outcomes == 2:
        return VetoSensitivity(
            unweighted_band_low=(0.4, 0.4),
            unweighted_band_high=(0.6, 0.6),
            band_widths=(0.2, 0.2),
            mean_band_width=0.2,
            weighted_mean=(0.5, 0.5),
            weighted_variance=(0.01, 0.01),
        )
    raise ValueError(
        "_make_veto_sensitivity supports n_outcomes of 2, 4 or 6, "
        f"got {n_outcomes}"
    )


def _make_ranked_entry(predicted_veto, series, *, veto_probability=0.4,
                       per_map=()):
    """Build a synthetic :class:`RankedVetoPrediction` entry.

    Wraps the given sequence in a minimal inner
    :class:`PredictionResult` (``veto_sensitivity`` ``None`` and an
    empty nested ``top_vetos``) so a listing entry is value-complete
    without a ``Predictor``.

    Args:
        predicted_veto: The entry's veto action sequence.
        series: The entry's exact-M30 :class:`SeriesPrediction`.
        veto_probability: The exact joint probability assigned to the
            entry.
        per_map: The entry's played-map records (defaults to empty).

    Returns:
        A frozen :class:`RankedVetoPrediction` whose ``result`` carries
        the given sequence, series and per-map records.

    Raises:
        Nothing.
    """
    inner = PredictionResult(
        predicted_veto=tuple(predicted_veto),
        per_map=tuple(per_map),
        series=series,
        veto_sensitivity=None,
    )
    return RankedVetoPrediction(
        veto_probability=veto_probability, result=inner
    )


# Sentinel so a caller can pass ``veto_sensitivity=None`` explicitly to
# exercise the D7 guard, distinct from "use the default real record".
_UNSET = object()


def _make_result(*, predicted_veto=None, per_map=(), series=None,
                 veto_sensitivity=_UNSET, top_vetos=()):
    """Build a synthetic top-level :class:`PredictionResult`.

    Args:
        predicted_veto: The greedy veto sequence (defaults to
            :func:`_make_actions`).
        per_map: The greedy veto's played-map records (defaults to
            empty).
        series: The top-level M31 :class:`SeriesPrediction` (defaults
            to a Bo3 four-way distribution).
        veto_sensitivity: The top-level spread summary (defaults to a
            real :func:`_make_veto_sensitivity` record sized to
            ``len(series.probabilities)``; pass ``None`` explicitly to
            exercise the D7 guard).
        top_vetos: The ranked listing entries (defaults to empty).

    Returns:
        A frozen :class:`PredictionResult` carrying the given fields.

    Raises:
        ValueError: If ``veto_sensitivity`` is left as the default and
            ``series.probabilities`` has a length other than ``2``,
            ``4`` or ``6`` — propagated unchanged from
            :func:`_make_veto_sensitivity`.
    """
    if predicted_veto is None:
        predicted_veto = _make_actions()
    if series is None:
        series = _make_series((0.4, 0.3, 0.2, 0.1), 3)
    if veto_sensitivity is _UNSET:
        veto_sensitivity = _make_veto_sensitivity(len(series.probabilities))
    return PredictionResult(
        predicted_veto=tuple(predicted_veto),
        per_map=tuple(per_map),
        series=series,
        veto_sensitivity=veto_sensitivity,
        top_vetos=tuple(top_vetos),
    )


def _team_names():
    """Build the synthetic ``team_id → display name`` mapping used by tests.

    Returns:
        The dict ``{"A": "Team A", "B": "Team B"}``.

    Raises:
        Nothing.
    """
    return {"A": "Team A", "B": "Team B"}


def _make_spec(match_id="1", *, best_of="Bo3", best_of_int=3,
               team_a_id="A", team_b_id="B", scheduled_at=None,
               event="Example Event", series_stage=None):
    """Build a synthetic :class:`FixtureSpec`.

    Args:
        match_id: The fixture's match id.
        best_of: The series length string.
        best_of_int: The derived map count (must agree with
            ``best_of``).
        team_a_id: Team A's id.
        team_b_id: Team B's id.
        scheduled_at: The scheduled-at ISO string (defaults to a
            near-future value after the tests' usual as-of dates).
        event: The fixture's event display string (defaults to the
            original "Example Event" so existing callers' behaviour is
            unchanged; the P7b fixture generator passes real-stage
            names for display realism).
        series_stage: The optional vlr series-stage label (M47.1d).

    Returns:
        A frozen :class:`FixtureSpec` with the given fields.

    Raises:
        Nothing.
    """
    if scheduled_at is None:
        scheduled_at = "2026-09-13T10:00:00"
    return ep.FixtureSpec(
        match_id=match_id,
        event=event,
        scheduled_at=scheduled_at,
        best_of=best_of,
        best_of_int=best_of_int,
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        series_stage=series_stage,
    )


def _stub_matches_df():
    """Build the synthetic matches table backing the name-map stubs.

    Returns:
        A ``pandas.DataFrame`` mapping ``"A"`` → ``"Team A"`` and
        ``"B"`` → ``"Team B"``, carrying the four id/name columns plus
        ``date``, ``match_id``, ``event_name``, ``status``,
        ``team1_score``, ``team2_score`` and ``best_of``. The single
        row's event is ``"Stub Event"`` (never in the results scope)
        and its ``match_id`` ``"0"`` has no forecast-log entry, so
        existing export tests produce ``results: []``.

    Raises:
        Nothing.
    """
    return pd.DataFrame(
        {
            "match_id": ["0"],
            "event_name": ["Stub Event"],
            "status": ["completed"],
            "date": ["2026-01-01"],
            "team1_id": ["A"],
            "team1_name": ["Team A"],
            "team2_id": ["B"],
            "team2_name": ["Team B"],
            "team1_score": [2],
            "team2_score": [0],
            "best_of": ["Bo3"],
        }
    )


def _load_matches_table_stub(matches_df, output_dir, version):
    """A ``load_matches_table`` stand-in returning a fixed DataFrame.

    Args:
        matches_df: The DataFrame to return on every call.
        output_dir: Ignored (matches the real loader's signature).
        version: Ignored (matches the real loader's signature).

    Returns:
        ``matches_df`` unchanged.

    Raises:
        Nothing.
    """
    return matches_df


class _StubPredictor:
    """A recording stand-in for ``drivers.predict.Predictor``.

    When called (as the monkeypatched ``drivers.predict.Predictor``) it
    records the construction keyword arguments and returns itself; its
    ``predict`` method records each call and returns the next canned
    result from ``results`` (cycled), or raises ``error`` when set — so
    tests can drive the export loop without real artifacts.

    Attributes:
        construction_kwargs: A list of the keyword dicts passed to each
            construction call (one entry per ``__call__`` invocation).
        calls: A list of 8-tuples recording every ``predict`` call's
            ``(team_a, team_b, best_of, map_pool, as_of_date, top_n,
            event_name, series_stage)``.
    """

    def __init__(self, results=(), error=None):
        """Initialize the stub with its canned behaviour.

        Args:
            results: An iterable of ``PredictionResult`` objects to
                return from successive ``predict`` calls, cycled.
            error: An optional exception instance to raise from every
                ``predict`` call when set (overrides ``results``).

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.results = list(results)
        self.error = error
        self.construction_kwargs = []
        self.calls = []
        self._index = 0

    def __call__(self, output_dir, version, *, n_samples, seed, ci_level,
                 **kwargs):
        """Record one construction and return this instance.

        Args:
            output_dir: The ``--output-dir`` value (a ``Path``).
            version: The ``--version`` value.
            n_samples: The ``--n-samples`` knob.
            seed: The ``--seed`` knob.
            ci_level: The ``--ci-level`` knob.
            **kwargs: Any additional construction keyword arguments
                (e.g. ``bootstrap_models``), recorded verbatim so tests
                can assert they were *not* passed by the export (D10).

        Returns:
            ``self``, so the constructed "predictor" is this stub.

        Raises:
            Nothing.
        """
        self.construction_kwargs.append(
            {
                "output_dir": output_dir,
                "version": version,
                "n_samples": n_samples,
                "seed": seed,
                "ci_level": ci_level,
                **kwargs,
            }
        )
        return self

    def predict(self, team_a, team_b, best_of, map_pool, as_of_date, *,
                top_n, event_name=None, series_stage=None):
        """Record one call and return the next canned result.

        Args:
            team_a: The queried team A id.
            team_b: The queried team B id.
            best_of: The ``"Bo<N>"`` string.
            map_pool: The fixture's scheduled-date era pool (task
                134 D2).
            as_of_date: The shared as-of ISO string.
            top_n: The ``--top-n`` knob.
            event_name: The fixture's event string (P17b; the export
                always passes ``spec.event``).
            series_stage: The fixture's optional series-stage label
                (M47.1d).

        Returns:
            The next canned ``PredictionResult`` from ``results``,
            cycled.

        Raises:
            The configured ``error`` instance, when ``error`` is set.
            RuntimeError: If ``error`` is ``None`` and ``results`` is
                empty (a test-setup mistake, never swallowed by the
                export's ``PER_FIXTURE_ERRORS``).
        """
        self.calls.append(
            (team_a, team_b, best_of, map_pool, as_of_date, top_n,
             event_name, series_stage)
        )
        if self.error is not None:
            raise self.error
        if not self.results:
            raise RuntimeError(
                "_StubPredictor.predict called with no canned results "
                "and no error"
            )
        result = self.results[self._index % len(self.results)]
        self._index += 1
        return result


def _write_json(path, obj):
    """Write ``obj`` to ``path`` as the repo's JSON serialization.

    Args:
        path: The destination file path.
        obj: The JSON-serializable object to write.

    Returns:
        None.

    Raises:
        TypeError: If ``obj`` is not JSON-serializable (propagated from
            ``json.dumps``).
        OSError: If the file cannot be written.
    """
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _run_export_main(
    tmp_path, monkeypatch, records, argv, stub, matches_df=None
):
    """Run :func:`ep.main` with stubbed predictor/table loading.

    Writes ``records`` to ``tmp_path/fixtures.json``, stubs
    ``evaluate.load_matches_table`` to return ``matches_df`` (or the
    default synthetic frame) and ``predict.Predictor`` to ``stub``, then
    invokes ``ep.main`` with ``--output-dir tmp_path --version v1
    --fixtures <the written file>`` plus the caller's extra ``argv``.

    Args:
        tmp_path: The pytest tmp dir.
        monkeypatch: The pytest monkeypatch fixture.
        records: The fixtures list to write.
        argv: Extra CLI arguments (after the shared three).
        stub: The ``_StubPredictor`` instance to stand in for
            ``drivers.predict.Predictor``.
        matches_df: An optional custom matches DataFrame; defaults to
            :func:`_stub_matches_df`.

    Returns:
        The ``stub`` instance (so the caller can assert recorded
        construction/predict calls).

    Raises:
        Anything :func:`ep.main` raises (the caller asserts on it).
    """
    fixtures_path = tmp_path / "fixtures.json"
    _write_json(fixtures_path, {"fixtures": records})
    if matches_df is None:
        matches_df = _stub_matches_df()
    monkeypatch.setattr(
        ep.evaluate,
        "load_matches_table",
        partial(_load_matches_table_stub, matches_df),
    )
    monkeypatch.setattr(ep.predict, "Predictor", stub)
    ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--fixtures", str(fixtures_path),
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root", str(tmp_path / "no_such_logo_root"),
        ]
        + argv
    )
    return stub
