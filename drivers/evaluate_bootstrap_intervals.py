"""Bootstrap prediction-interval driver — the M36 epistemic report (roadmap M36).

The orchestration half of M36 (bootstrap prediction intervals,
epistemic): resamples the M10 ``"train"`` split with replacement at the
*match* level (a block bootstrap — the M36 plan assumption 2), refits
the Stage-2 map model (``models.ordinal_logit``) per replicate, and
propagates the spread of the replicate predictions into per-map
(4-way) and per-series (K-way scoreline) percentile intervals, reported
alongside ``n_games_backing`` per map. The pure interval-math helpers
live in :mod:`evaluation.bootstrap_intervals` (a downward-only
``evaluation/`` module with no orchestration, per the module-boundary
DAG); this driver owns the "resample + refit + run the M31 pipeline B
times" loop because only ``drivers/`` may depend upward on
``drivers.training_data`` and laterally on the sibling
``evaluation.veto_marginalized_series`` /
``evaluation.series_evaluation`` modules.

Phase 6 framing (restated here, do not re-derive later): M36
(epistemic — parameter uncertainty from a finite training sample), M37
(structural — spread across sampled veto sequences, resolves the moment
the veto happens) and M38 (calibration/reliability) are **three
distinct components, reported separately, never collapsed into one
number**. This driver builds ONLY the epistemic component. It must not
sample multiple veto sequences *for the purpose of measuring their
spread* (that is M37's job) and must not touch calibration/reliability
diagrams (M38). Where the pipeline needs *a* veto sample to propagate
Stage-2 spread into a series number, the veto-sampling randomness is
held **fixed** across bootstrap replicates: every series-level model
closure is constructed with a **freshly reconstructed**
``numpy.random.default_rng(veto_seed)`` — never advanced across
replicates — so the reported series spread is attributable to Stage-2
parameter uncertainty only, not to veto-sequence variance. **This
fixed-veto-rng mechanism is easy to misread as a bug** (advancing the
veto rng across replicates would silently reintroduce structural veto
variance into what is supposed to be a pure epistemic measurement); it
is deliberate and documented.

Scope decisions (recorded here, do not re-derive later; all are the M36
plan's assumptions, restated for REVIEW):

1. **Only the Stage-2 map model is bootstrapped.** The M27/M28
   conditional-logit ban/pick predictors (Stage 1) are loaded as fixed,
   already-fitted artifacts and reused unchanged across every bootstrap
   replicate, exactly as ``drivers/evaluate_series.py`` loads them.
   Bootstrapping the veto predictors too would mix epistemic parameter
   uncertainty from two different stages and would overlap with M37's
   explicit remit (veto-conditional variance).
2. **Resample unit is the match, not the map row.** Each draw
   resamples whole matches with replacement, carrying every map of a
   resampled match into the resampled training set together (see
   :func:`drivers.training_data.assemble_bootstrap_design_matrix`).
3. **Two separate replicate counts, sized from measured wall-clock**
   (this is the task's dominant cost risk; the numbers below were
   measured on real v1 fitted models by the BUILD phase, mirroring the
   "probe timed, then choose default from measurement" precedent of
   tasks 036/037/038):
   - Per-map replicates: each replicate rebuilds the full train
     design matrix (209 v1 train maps, ~0.12 s of feature-vector
     computation per row), refits the ordinal logit (~0.35 s), and
     scores the ~35 v1 held-out test maps (~0.12 s each) — measured
     ~30 s per replicate on real v1 data, so :data:`DEFAULT_N_BOOTSTRAP_MAP`
     (12) lands the per-map section around 6 minutes.
   - Per-series replicates: each replicate runs the *entire* M31
     veto-marginalized pipeline over all 15 held-out v1 test series;
     measured ~1.1 s per sampled veto sequence per series on real v1
     fitted models (i.e. ~17 s per series pass at
     ``n_samples=1``), so the series section cost is dominated by
     ``n_bootstrap_series + 1`` (the +1 is the nominal point
     estimate) series passes at :data:`DEFAULT_VETO_N_SAMPLES` (2):
     :data:`DEFAULT_N_BOOTSTRAP_SERIES` (12) + 1 nominal → 13 × ~33 s
     ≈ 7 minutes. The two sections together land around 13 minutes,
     within the plan's ~15-20 minute budget; both counts are CLI
     flags, not constants.
   - The feature-vector recomputation per replicate is a **known
     future-milestone optimization, not a defect**: caching/reusing
     feature vectors across replicates would require reworking the M31
     pipeline's opaque ``map_model_fn`` to expose a feature cache, a
     nontrivial architecture change out of scope for an M-sized task
     (M36 plan assumption 8).
4. **Independent per-category percentile bands, not a joint simplex
   region.** For each of the 4 (per-map) or K (per-series scoreline)
   categories, the interval is the ``[ci_level low-percentile,
   ci_level high-percentile]`` of that category's probability across
   the replicate models, computed independently per category via
   :func:`evaluation.bootstrap_intervals.replicate_matrix_intervals`.
   The K bands are marginal bands and do not jointly form a calibrated
   region on the simplex — documented in the module, the helper module,
   and the artifact (``interval_definition`` key) so it is not misread
   as a joint credible region. Default ``ci_level = 0.90`` (5th/95th
   percentiles), chosen over 0.95 because a 95% percentile estimate is
   noisier at the replicate counts this task's wall-clock budget can
   afford; exposed as ``--ci-level``.
5. **Non-converged replicate fits are kept, not dropped.** A
   non-converged ``models.ordinal_logit.fit`` ("hit ``max_iter`` /
   line-search failure") is still a valid, if suboptimal, model, and
   dropping some replicates would silently bias the percentile bands
   toward whichever resamples happened to converge. The artifact
   reports ``n_bootstrap_map_converged`` /
   ``n_bootstrap_series_converged`` as transparency diagnostics, not
   filters.
6. **Two independent, separately-flagged seeds.** ``--bootstrap-seed``
   seeds one ``numpy.random.default_rng`` consumed *sequentially*:
   first the ``n_bootstrap_map`` match-resampling draws for the per-map
   section, then a **fresh independent** draw of ``n_bootstrap_series``
   more for the series section (documented choice: the series replicate
   models are *not* the first ``n_bootstrap_series`` of the map
   replicate models — either is defensible per the plan, and the fresh
   draw keeps the two sections' replicate sets independent). The same
   seed reproduces byte-identical resamples and therefore
   byte-identical refit models. ``--veto-seed`` is a *separate* flag
   reconstructed as a fresh ``numpy.random.default_rng(veto_seed)``
   identically for every single series-level model closure (nominal and
   every replicate), never advanced across them — the mechanism that
   isolates the epistemic component (see the Phase 6 note above).
7. **No hyperparameter flags.** Each bootstrap refit uses
   ``models.ordinal_logit.fit``'s existing defaults, matching
   ``drivers/train_ordinal_logit.py``'s "no hyperparameter flags"
   precedent; tuning is out of scope. The nominal Stage-2 model is fit
   once over the full ``"train"`` split exactly like
   ``drivers/train_ordinal_logit.py`` does — the point estimate every
   interval is centered informationally around (reported in the
   artifact even though the intervals themselves come from the
   replicates, not from the nominal model).
8. **Held-out scope: the test split, both stages.** Per-map intervals
   are computed over ``evaluation.harness.build_held_out_maps(...,
   split="test")`` (the ~35 v1 test maps M34/M35 already evaluate
   over); series intervals over
   ``evaluation.series_evaluation.build_held_out_series(...,
   split="test")`` (the 15 v1 test series M33b already evaluates
   over). Both reuse the identical fitted-model wiring
   ``drivers/evaluate_series.py`` established (``_load_fitted_models``
   — copied into this driver per the repo's convention that each
   ``evaluate_*.py`` driver independently duplicates this helper, the
   same choice ``drivers/evaluate_compounding_diagnostics.py`` made
   and flagged). This task does **not** implement a general
   "predict interval for an arbitrary future match" entry point — that
   is M39's job — but the pure helpers in
   :mod:`evaluation.bootstrap_intervals` are written generically enough
   that M39 can reuse them directly against a list of already-fitted
   replicate models.

**Prerequisite artifacts.** This driver depends on
``drivers/train_ordinal_logit.py``, ``drivers/train_conditional_logit_ban.py``
and ``drivers/train_conditional_logit_pick.py`` having already been
run for the requested version (three artifacts, mirroring
``drivers/evaluate_series.py``'s prerequisite pattern). A missing
artifact raises ``FileNotFoundError`` unchanged — no silent fallback,
the same "run the training driver first" doctrine every existing
``evaluate_*.py`` driver follows. The nominal Stage-2 refit and every
bootstrap refit happen at runtime inside this driver (they are not
artifacts).

**The ``--veto-n-samples`` default is a measured wall-clock choice, not
a guess.** The nominal and every series replicate use the *same*
``veto_n_samples`` (a single knob): ~1.1 s per sampled sequence per
series on real v1 fitted models, so :data:`DEFAULT_VETO_N_SAMPLES` (2)
lands each series pass (15 series) around 33 s. Because the veto rng is
held fixed across replicates, the *same* sampled veto sequences feed
every replicate, so the smaller ``n_samples`` adds the same structural
sampling noise to every replicate's aggregate (a shared offset that does
not widen the measured epistemic spread) — the fidelity of each
replicate's *point* estimate is lower than ``evaluate_series.py``'s
default of 10, and the reported nominal series vectors here therefore
use ``veto_n_samples``, not evaluate_series' ``DEFAULT_N_SAMPLES``;
recorded explicitly so the two drivers' nominal series numbers are not
compared as if they were the same knob.

Artifact written per run (scoped by dataset version):

- ``data/<version>/bootstrap_intervals_report.json`` — a dict with
  keys ``"interval_definition"`` (a plain-string restatement of the
  marginal-bands-not-joint-region caveat, decision 4), ``"config"``
  (``n_bootstrap_map``, ``n_bootstrap_series``,
  ``n_bootstrap_map_converged``, ``n_bootstrap_series_converged``,
  ``bootstrap_seed``, ``veto_seed``, ``veto_n_samples``, ``ci_level``),
  ``"per_map"`` (a list, one entry per held-out test map: the
  identifying columns, ``outcome_ordinal``, ``nominal`` (the 4-vector),
  ``interval_low`` / ``interval_high`` (the two 4-vectors of band
  endpoints), and ``n_games_backing`` (int, the weaker side's as-of
  per-map game count)) and ``"series"`` (a list, one entry per held-out
  test series: the identifying columns, ``outcome_index``, ``nominal``
  / ``interval_low`` / ``interval_high`` (K-vectors),
  ``played_maps`` (the series' actual played map names in play order)
  and ``n_games_backing`` (an int per played map, list-aligned with
  ``played_maps``)). Written with ``json.dumps(..., indent=2,
  sort_keys=True)`` plus a trailing newline (the repo-wide
  convention).

**Model-form versions run the M52 coverage evaluation.** When a
``model_form.json`` sidecar is present the driver runs the model-form
coverage path instead of the v1 sections: Part S simulates labels from
the fitted base model's raw probabilities at the train design, refits K
block-bootstrap replicates per simulation and measures simulated
coverage at the held-out test rows (levels 0.90 and 0.80, including the
map-winner ``p0+p1`` band); Part R scores the real seed-2026 replicates
with the served shared base temperature over the held-out test split
(point-in-band rates, band widths, and a 5-quantile-bin reliability
table). It gates on C1 (simulated mean per-category coverage at 0.90 in
[0.70, 0.98] and every category >= 0.60), C2 (real mean per-category
point-in-band rate at 0.90 >= 0.70) and C3 (every replicate finite),
writes ``<output_dir>/<version>/bootstrap_intervals_report.json`` with
``gates`` and ``passed``, and logs one summary line. ``--n-sim`` and
``--sim-seed`` control the simulation count and seed. The v1 sections
are unchanged.

Exit codes:

- ``0`` — always. The hard failures are raises instead, mirroring the
  rest of ``drivers/``'s raise-for-invariant-break doctrine.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import evaluate, train_model_form, training_data
from evaluation import (
    bootstrap_intervals,
    harness,
    series_evaluation,
    veto_marginalized_series,
)
from features import elo, map_win_rate
from models import (
    _shared,
    conditional_logit_ban,
    conditional_logit_pick,
    ordinal_logit,
    temperature_scaling,
)
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The two replicate counts and the two seeds, chosen from measured
# wall-clock on real v1 fitted models (documented in the module
# docstring, decision 3/6): ~30 s per per-map replicate (train-matrix
# rebuild + refit + scoring the ~35 test maps) and ~1.1 s per sampled
# veto sequence per series (so ~33 s per series pass at
# DEFAULT_VETO_N_SAMPLES = 2 over the 15 v1 test series). The two
# defaults together land the full real-v1 run around 13 minutes, within
# the plan's ~15-20 minute budget; both counts are CLI flags, not
# constants-of-convenience, and both seeds follow the repo's "current
# year" seed convention already used by drivers/evaluate_series.py.
DEFAULT_N_BOOTSTRAP_MAP = 12
DEFAULT_N_BOOTSTRAP_SERIES = 12
DEFAULT_BOOTSTRAP_SEED = 2026
DEFAULT_VETO_SEED = 2026
DEFAULT_VETO_N_SAMPLES = 2
DEFAULT_CI_LEVEL = 0.90
# Model-form simulation-coverage defaults (M52, D6): --n-sim and
# --sim-seed are overridden on the real run by the item-11 S formula.
DEFAULT_N_SIM = 50
DEFAULT_SIM_SEED = 135


def _load_fitted_models(
    output_dir: Path, version: str
) -> tuple[object, object, object]:
    """Load the three fitted model artifacts this driver needs.

    Reconstructs the fitted M20 ordinal-logit model from
    ``ordinal_logit_model.json``, the fitted M27 conditional-logit ban
    model from ``conditional_logit_ban_model.json``, and the fitted M28
    conditional-logit pick model from ``conditional_logit_pick_model.json``
    via each module's own ``from_dict`` — the exact artifact-loading
    pattern ``drivers/evaluate_series.py::_load_fitted_models`` already
    provides, copied (not imported) into this driver per the repo's
    convention that each ``evaluate_*.py`` driver independently
    duplicates this helper (the same choice
    ``drivers/evaluate_compounding_diagnostics.py`` made and flagged —
    flagged here too: a shared loading spot would be a refactor
    opportunity, out of scope for this task). The three ``from_dict``
    calls are deliberately independent of each other and of the five
    input tables, so a missing artifact fails fast with the standard
    "run the training driver first" signal. Note the ordinal artifact is
    *not* the model used for the intervals: the driver refits the
    nominal Stage-2 model at runtime and bootstraps further replicates;
    this load only provides the fixed Stage-1 ban/pick artifacts plus
    the (unused for scoring here) nominal artifact for consistency with
    ``evaluate_series.py``'s wiring.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g. ``"v1"``).

    Returns:
        A ``(ordinal_model, ban_model, pick_model)`` tuple of the three
        deserialized fitted models, in the order the driver wires them
        (the ban/pick models feed the ``predictor_fn_by_action`` dict;
        the ordinal model is loaded for wiring parity but the driver
        refits its own nominal/bootstrap Stage-2 models at runtime).

    Raises:
        FileNotFoundError: If any of the three model artifacts does not
            exist for the requested version (i.e. the corresponding
            training driver has not been run for it) — propagated
            unchanged from ``open()`` as a clear "run the training
            driver first" signal, never wrapped or silently skipped.
        KeyError: If an artifact dict lacks a required key (propagated
            from the ``from_dict`` calls).
        ValueError: If an artifact's shapes are inconsistent (propagated
            from the ``from_dict`` calls).
    """
    ordinal_model = ordinal_logit.from_dict(
        json.loads(
            (
                output_dir / version / "ordinal_logit_model.json"
            ).read_text(encoding="utf-8")
        )
    )
    ban_model = conditional_logit_ban.from_dict(
        json.loads(
            (
                output_dir
                / version
                / "conditional_logit_ban_model.json"
            ).read_text(encoding="utf-8")
        )
    )
    pick_model = conditional_logit_pick.from_dict(
        json.loads(
            (
                output_dir
                / version
                / "conditional_logit_pick_model.json"
            ).read_text(encoding="utf-8")
        )
    )
    return ordinal_model, ban_model, pick_model


def _map_four_way_vector(
    map_model_fn,
    row,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
) -> list[float]:
    """Predict one held-out map row with a 6-argument map model closure.

    Calls the generic model-interface closure (the shape
    ``models.ordinal_logit.make_model_fn`` produces) once for a held-out
    map row, extracting the four arguments from the row's
    ``team1_id``/``team2_id``/``map_name``/``date`` fields and passing
    the full tables through unchanged (the as-of leakage boundary is the
    model's own responsibility, inherited from ``utils.asof``'s strict
    ``<`` cutoff). The returned vector is converted to a plain ``list``
    so it is JSON-serializable and matrix-stackable.

    Args:
        map_model_fn: Any callable satisfying the generic model
            interface ``(team1_id, team2_id, map_name, date,
            matches_df, maps_df) -> Sequence[float]``.
        row: A held-out map row (``itertuples``-style) carrying
            ``team1_id``, ``team2_id``, ``map_name`` and ``date``.
        matches_df: The full materialised ``matches`` table, passed
            through to ``map_model_fn`` unchanged.
        maps_df: The full materialised ``maps`` table, passed through
            to ``map_model_fn`` unchanged.

    Returns:
        The model's 4-vector as a ``list`` of ``float`` in
        ``models._shared.OUTCOME_LABELS`` order.

    Raises:
        ValueError / KeyError: Propagated from ``map_model_fn`` (see
            :func:`models.ordinal_logit.make_model_fn`'s docstring).
    """
    return list(
        map_model_fn(
            row.team1_id,
            row.team2_id,
            row.map_name,
            row.date,
            matches_df,
            maps_df,
        )
    )


def _series_scoreline_vectors(
    held_out_series: pd.DataFrame,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    map_model_fn,
    predictor_fn_by_action: dict,
    veto_n_samples: int,
    veto_seed: int,
) -> list[list[float]]:
    """Score every held-out series with one Stage-2 model via the M31 pipeline.

    Runs the full M31 veto-marginalized pipeline once over the held-out
    series table: constructs
    :func:`evaluation.veto_marginalized_series.make_series_model_fn`
    with the given Stage-2 ``map_model_fn``, the fixed Stage-1
    ``predictor_fn_by_action`` dict, ``veto_n_samples``, and a **freshly
    reconstructed** ``numpy.random.default_rng(veto_seed)`` — the
    fixed-veto-rng mechanism (module docstring decision 6): every call
    to this helper for every model reconstructs the *same* rng, so every
    model's veto draws are the same draws and only the Stage-2
    coefficients differ between the returned vectors. Scores the
    held-out series via
    :func:`evaluation.series_evaluation.score_held_out_series` and
    returns each series' ``best_of + 1``-length scoreline probability
    vector in ``utils.series_paths.series_outcome_order`` order.

    Args:
        held_out_series: The held-out series table from
            :func:`evaluation.series_evaluation.build_held_out_series`.
        matches_df: The full materialised ``matches`` table.
        maps_df: The full materialised ``maps`` table.
        map_model_fn: The Stage-2 four-way per-map model closure for the
            model being scored (nominal or one bootstrap replicate).
        predictor_fn_by_action: The fixed Stage-1 ``"ban"``/``"pick"``
            conditional-logit predictor closures (identical for every
            model — decision 1).
        veto_n_samples: The M29 veto sequences sampled per series by the
            M31 pipeline (the driver's ``--veto-n-samples``).
        veto_seed: The seed reconstructed identically for every model's
            M31 rng (the driver's ``--veto-seed``); never advanced
            across models.

    Returns:
        A list of ``best_of + 1``-length ``float`` scoreline
        probability vectors, one per held-out series in table order.

    Raises:
        ValueError / KeyError / TypeError: Propagated from
            :func:`evaluation.veto_marginalized_series.make_series_model_fn`
            / :func:`evaluation.series_evaluation.score_held_out_series`
            (see those docstrings — e.g. a degenerate all-zero-
            probability sample set, a wrong-length scored vector, a
            malformed ``best_of``).
    """
    # Freshly reconstructed rng per model — never advanced across
    # replicates (the fixed-veto-rng mechanism, decision 6). This is
    # deliberately identical for every model; do not "fix" it to reuse a
    # single rng object.
    rng = np.random.default_rng(veto_seed)
    series_model_fn = veto_marginalized_series.make_series_model_fn(
        map_model_fn,
        predictor_fn_by_action,
        n_samples=veto_n_samples,
        rng=rng,
    )
    scored = series_evaluation.score_held_out_series(
        series_model_fn, held_out_series, matches_df, maps_df
    )
    return [list(vector) for vector in scored["probabilities"]]


def _games_backing_for_map(
    team1_id: str,
    team2_id: str,
    map_name: str,
    date: str,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
) -> int:
    """Compute one map's ``n_games_backing`` via the shared feature estimator.

    Queries :func:`features.map_win_rate.team_map_win_rate` for both
    teams (with :data:`features.map_win_rate.DEFAULT_K` — the same as-of
    cutoff Stage 2's own ``map_win_rate_diff`` feature uses; ``k`` only
    affects the shrunk ``mean``/``variance``, never the ``games``
    count, so the specific ``k`` does not change the result) and returns
    :func:`evaluation.bootstrap_intervals.n_games_backing` —
    ``min(games_team1, games_team2)``, the weaker side's as-of, map-
    specific sample size backing this prediction (M36 plan assumption
    9: ``min``, not ``sum``, so a data-rich side never overstates
    confidence against a brand-new opponent).

    Args:
        team1_id: The queried team1's stable id.
        team2_id: The queried team2's stable id.
        map_name: The map to query backing for.
        date: The as-of cutoff (the map's own match date; strict ``<``).
        matches_df: The full materialised ``matches`` table.
        maps_df: The full materialised ``maps`` table.

    Returns:
        ``min(team1_games, team2_games)`` as an ``int``; ``0`` when
        either side has no as-of games on that map.

    Raises:
        ValueError: If the query date is null/unparseable/timezone-aware
            or an as-of map has a tied/null score (propagated from
            :func:`features.map_win_rate.team_map_win_rate`).
        KeyError: If either table lacks a required column (propagated
            from the same call).
        TypeError: If the query date is list-like (propagated from the
            same call).
    """
    games_a = map_win_rate.team_map_win_rate(
        team1_id,
        map_name,
        date,
        matches_df,
        maps_df,
        map_win_rate.DEFAULT_K,
    ).games
    games_b = map_win_rate.team_map_win_rate(
        team2_id,
        map_name,
        date,
        matches_df,
        maps_df,
        map_win_rate.DEFAULT_K,
    ).games
    return bootstrap_intervals.n_games_backing(games_a, games_b)


def _write_json_atomic(path: Path, obj: dict) -> None:
    """Write one JSON report atomically with the deterministic format.

    Args:
        path: The destination report path; its parent is created if
            missing.
        obj: The JSON-serializable dict to write.

    Returns:
        Nothing.

    Raises:
        TypeError: If ``obj`` is not JSON-serializable.
        OSError: If the directory cannot be created, the temp file
            cannot be written, or ``os.replace`` fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass


def _predict_matrix(
    X: np.ndarray,
    model: ordinal_logit.OrdinalLogitModel,
    temperatures: np.ndarray,
) -> np.ndarray:
    """Predict four-way probabilities for a matrix under per-row temps.

    Standardizes the whole matrix with the model's stored standardizer,
    computes ``eta`` per row and calls
    :func:`models.temperature_scaling.predict_proba_with_temperature`
    with each row's temperature.

    Args:
        X: The ``(n, p)`` raw feature matrix.
        model: The fitted ordinal model.
        temperatures: A length-``n`` array of positive temperatures.

    Returns:
        An ``(n, 4)`` float array of probabilities in ``OUTCOME_LABELS``
        order.

    Raises:
        ValueError: If shapes mismatch or a temperature is invalid
            (propagated from ``apply_standardizer`` /
            ``predict_proba_with_temperature``).
    """
    X_arr = np.asarray(X, dtype=float)
    temps = np.asarray(temperatures, dtype=float)
    if temps.shape[0] != X_arr.shape[0]:
        raise ValueError(
            f"temperatures has {temps.shape[0]} entries but X has "
            f"{X_arr.shape[0]} rows"
        )
    standardized = ordinal_logit.apply_standardizer(
        X_arr, model.standardizer_means, model.standardizer_stds
    )
    etas = standardized @ model.coefficients
    out = np.zeros((X_arr.shape[0], 4), dtype=float)
    for index in range(X_arr.shape[0]):
        out[index, :] = (
            temperature_scaling.predict_proba_with_temperature(
                float(etas[index]),
                model.thresholds,
                float(temps[index]),
            )
        )
    return out


def _models_finite(
    models: Sequence[ordinal_logit.OrdinalLogitModel],
) -> bool:
    """Report whether every model has finite coefficients/thresholds.

    Args:
        models: The fitted replicate models to check.

    Returns:
        ``True`` iff every model's coefficients and thresholds are
            finite.

    Raises:
        Nothing.
    """
    return all(
        bool(
            np.all(np.isfinite(model.coefficients))
            and np.all(np.isfinite(model.thresholds))
        )
        for model in models
    )


def _band_hits_and_widths(
    replicate_matrix: np.ndarray,
    truth: np.ndarray,
    ci_level: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-map category band hits and widths.

    Args:
        replicate_matrix: ``(n_replicates, n_maps, 4)`` replicate
            probability tensor.
        truth: ``(n_maps, 4)`` truth/point probability matrix.
        ci_level: The band level in ``(0, 1)``.

    Returns:
        A ``(hits, widths)`` pair of ``(n_maps, 4)`` arrays: boolean
            ``[lo <= truth <= hi]`` per category and ``hi - lo`` widths.

    Raises:
        ValueError: If the tensor/truth shapes mismatch or a band call
            rejects its inputs.
    """
    n_maps = replicate_matrix.shape[1]
    hits = np.zeros((n_maps, 4), dtype=bool)
    widths = np.zeros((n_maps, 4), dtype=float)
    for map_index in range(n_maps):
        bands = bootstrap_intervals.replicate_matrix_intervals(
            replicate_matrix[:, map_index, :], ci_level=ci_level
        )
        low = np.asarray([lo for lo, _hi in bands], dtype=float)
        high = np.asarray([hi for _lo, hi in bands], dtype=float)
        hits[map_index] = (truth[map_index] >= low) & (
            truth[map_index] <= high
        )
        widths[map_index] = high - low
    return hits, widths


def _map_winner_bands(
    replicate_matrix: np.ndarray,
    ci_level: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the per-map A-win probability band endpoints.

    Args:
        replicate_matrix: ``(n_replicates, n_maps, 4)`` replicate
            probability tensor.
        ci_level: The band level in ``(0, 1)``.

    Returns:
        A ``(low, high)`` pair of length-``n_maps`` arrays for the
            ``p0 + p1`` map-winner probability.

    Raises:
        ValueError: If the tensor is empty or a band call rejects it.
    """
    n_maps = replicate_matrix.shape[1]
    low = np.zeros(n_maps, dtype=float)
    high = np.zeros(n_maps, dtype=float)
    for map_index in range(n_maps):
        values = (
            replicate_matrix[:, map_index, 0]
            + replicate_matrix[:, map_index, 1]
        )
        lo, hi = bootstrap_intervals.percentile_interval(
            values, ci_level=ci_level
        )
        low[map_index] = lo
        high[map_index] = hi
    return low, high


def _width_summary(widths: np.ndarray) -> dict:
    """Summarize band widths with mean/median/p75/max.

    Args:
        widths: A 1-D array of ``hi - lo`` widths.

    Returns:
        A dict with float ``mean``, ``median``, ``p75`` and ``max``
        entries.

    Raises:
        ValueError: If ``widths`` is empty.
    """
    arr = np.asarray(widths, dtype=float)
    if arr.size == 0:
        raise ValueError("width summary requires at least one value")
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75.0)),
        "max": float(np.max(arr)),
    }


def _reliability_bins(
    served_win: np.ndarray,
    band_low: np.ndarray,
    band_high: np.ndarray,
    actual_win: np.ndarray,
) -> list[dict]:
    """Build the 5 quantile-bin reliability table for the map-winner.

    Args:
        served_win: Served ``p0 + p1`` per test map.
        band_low: Map-winner band lower endpoint per test map.
        band_high: Map-winner band upper endpoint per test map.
        actual_win: Boolean actual A-win per test map.

    Returns:
        A list of 5 dicts (one per quantile bin) with ``bin``, ``n``,
        ``mean_point``, ``mean_low``, ``mean_high``, ``a_win_rate`` and
        ``wilson_90`` (all null except ``bin``/``n`` when a bin is
        empty).

    Raises:
        Nothing.
    """
    edges = np.quantile(served_win, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    bin_index = np.clip(
        np.searchsorted(edges[1:-1], served_win, side="right"), 0, 4
    )
    rows: list[dict] = []
    for bin_id in range(5):
        mask = bin_index == bin_id
        n = int(mask.sum())
        if n == 0:
            rows.append(
                {
                    "bin": bin_id,
                    "n": 0,
                    "mean_point": None,
                    "mean_low": None,
                    "mean_high": None,
                    "a_win_rate": None,
                    "wilson_90": None,
                }
            )
            continue
        successes = int(actual_win[mask].sum())
        low, high = bootstrap_intervals.wilson_interval(
            successes, n, 0.90
        )
        rows.append(
            {
                "bin": bin_id,
                "n": n,
                "mean_point": float(np.mean(served_win[mask])),
                "mean_low": float(np.mean(band_low[mask])),
                "mean_high": float(np.mean(band_high[mask])),
                "a_win_rate": float(successes / n),
                "wilson_90": [low, high],
            }
        )
    return rows


def _run_model_form_coverage(
    args: argparse.Namespace,
    output_dir: Path,
    form_artifact: dict,
) -> int:
    """Run the M52 model-form simulation + real-held-out coverage report.

    Part S simulates labels from the fitted base model's raw
    probabilities at ``X_train``, refits K block-bootstrap replicates
    per simulation and measures simulated truth coverage at test rows
    (0.90 and 0.80). Part R evaluates the real seed-2026 replicates at
    the served shared temperature over the real held-out test split:
    point-in-band rates, band widths and a quantile-bin reliability
    table. Writes the report atomically and logs one summary line.

    Args:
        args: The parsed CLI arguments.
        output_dir: The resolved ``--output-dir`` path.
        form_artifact: The validated ``model_form.json`` sidecar dict.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If the inputs are malformed or the temperature
            artifact is stale against the base ordinal model.
        FileNotFoundError: If a required table/artifact is missing.
        AssertionError: If a valid persisted replicate file disagrees
            with the refit real replicates.
        OSError / TypeError: If the report cannot be written.
    """
    version_dir = output_dir / args.version
    matches_df = evaluate.load_feature_matches_table(
        output_dir, args.version
    )
    maps_df = evaluate.load_maps_table(output_dir, args.version)
    labels_df = evaluate.load_labels_table(output_dir, args.version)
    splits_df = evaluate.load_splits_table(output_dir, args.version)
    player_map_stats_df = evaluate.load_player_map_stats_table(
        output_dir, args.version
    )
    base_path = version_dir / "ordinal_logit_model.json"
    with open(base_path, encoding="utf-8") as handle:
        base_model = ordinal_logit.from_dict(json.load(handle))
    temp_path = version_dir / "temperature_scaling_model.json"
    with open(temp_path, encoding="utf-8") as handle:
        temp_model = temperature_scaling.from_dict(json.load(handle))
    if not np.allclose(temp_model.thresholds, base_model.thresholds):
        raise ValueError(
            "temperature_scaling_model.json was calibrated against a "
            "different ordinal_logit_model.json; re-run "
            "train_temperature_scaling.py"
        )
    design = train_model_form.build_model_form_design(
        form_artifact["model_form"]["name"],
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        player_map_stats_df,
    )
    region = _shared.region_spec_from_dict(form_artifact["region_spec"])
    held_out_maps = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df, split="test"
    )
    X_test = _shared.build_region_feature_matrix(
        held_out_maps, matches_df, maps_df, player_map_stats_df, region
    )
    y_test = held_out_maps["outcome_ordinal"].to_numpy(dtype=int)
    n_test = len(held_out_maps)
    ones_test = np.ones(n_test, dtype=float)

    # Part S: simulation coverage in raw space (T = 1).
    n_train = len(design.rows)
    train_raw = _predict_matrix(
        design.X, base_model, np.ones(n_train, dtype=float)
    )
    test_raw = _predict_matrix(X_test, base_model, ones_test)
    train_cumulative = np.cumsum(train_raw, axis=1)
    rng = np.random.default_rng(args.sim_seed)
    hits_90 = np.zeros(4, dtype=np.int64)
    hits_80 = np.zeros(4, dtype=np.int64)
    win_hits_90 = 0
    win_hits_80 = 0
    sim_models_list: list[ordinal_logit.OrdinalLogitModel] = []
    truth_win = test_raw[:, 0] + test_raw[:, 1]
    for _ in range(args.n_sim):
        u = rng.random(n_train)
        y_sim = (u[:, None] >= train_cumulative).sum(axis=1)
        y_sim = np.clip(y_sim, 0, 3).astype(int)
        sim_design = replace(design, y=y_sim)
        replicate_models = train_model_form.fit_model_form_replicates(
            sim_design, args.n_bootstrap_map, rng
        )
        sim_models_list.extend(replicate_models)
        replicate_matrix = np.stack(
            [
                _predict_matrix(X_test, model, ones_test)
                for model in replicate_models
            ]
        )
        map_hits_90, _widths_90 = _band_hits_and_widths(
            replicate_matrix, test_raw, 0.90
        )
        hits_90 += map_hits_90.sum(axis=0)
        map_hits_80, _widths_80 = _band_hits_and_widths(
            replicate_matrix, test_raw, 0.80
        )
        hits_80 += map_hits_80.sum(axis=0)
        low_win_90, high_win_90 = _map_winner_bands(
            replicate_matrix, 0.90
        )
        win_hits_90 += int(
            (
                (truth_win >= low_win_90)
                & (truth_win <= high_win_90)
            ).sum()
        )
        low_win_80, high_win_80 = _map_winner_bands(
            replicate_matrix, 0.80
        )
        win_hits_80 += int(
            (
                (truth_win >= low_win_80)
                & (truth_win <= high_win_80)
            ).sum()
        )
    total_points = args.n_sim * n_test
    cov_90_categories = hits_90 / float(total_points)
    cov_80_categories = hits_80 / float(total_points)
    sim_summary = {
        "0.90": {
            "per_category": [float(v) for v in cov_90_categories],
            "mean": float(np.mean(cov_90_categories)),
            "map_winner": float(win_hits_90 / float(total_points)),
        },
        "0.80": {
            "per_category": [float(v) for v in cov_80_categories],
            "mean": float(np.mean(cov_80_categories)),
            "map_winner": float(win_hits_80 / float(total_points)),
        },
    }

    # Part R: real held-out test split centring.
    if temp_model.cross_temperature is not None:
        cross_mask = elo.cross_region_pair_mask(
            held_out_maps, matches_df
        )
    else:
        cross_mask = np.zeros(n_test, dtype=bool)
    selected_temps = np.asarray(
        [
            temperature_scaling.select_temperature(
                bool(is_cross),
                temp_model.temperature,
                temp_model.cross_temperature,
            )
            for is_cross in cross_mask
        ],
        dtype=float,
    )
    real_models = train_model_form.fit_model_form_replicates(
        design,
        args.n_bootstrap_map,
        np.random.default_rng(args.bootstrap_seed),
    )
    persisted_match: bool | None = None
    load_result = evaluate.load_model_form_replicates(
        output_dir, args.version
    )
    if load_result.status == "ok":
        persisted = list(load_result.replicates)
        if len(persisted) != len(real_models):
            raise AssertionError(
                "persisted replicates count differs from the refit count"
            )
        for refit_model, stored_model in zip(real_models, persisted):
            if not (
                np.allclose(
                    refit_model.coefficients,
                    stored_model.coefficients,
                )
                and np.allclose(
                    refit_model.thresholds,
                    stored_model.thresholds,
                )
                and np.allclose(
                    refit_model.standardizer_means,
                    stored_model.standardizer_means,
                )
                and np.allclose(
                    refit_model.standardizer_stds,
                    stored_model.standardizer_stds,
                )
            ):
                raise AssertionError(
                    "refit model-form replicates differ from the "
                    "persisted model_form_bootstrap_replicates.json"
                )
        persisted_match = True
    served_point = _predict_matrix(X_test, base_model, selected_temps)
    real_matrix = np.stack(
        [
            _predict_matrix(X_test, model, selected_temps)
            for model in real_models
        ]
    )
    real_hits, real_widths = _band_hits_and_widths(
        real_matrix, served_point, 0.90
    )
    point_in_band_categories = real_hits.mean(axis=0)
    win_low_90, win_high_90 = _map_winner_bands(real_matrix, 0.90)
    served_win = served_point[:, 0] + served_point[:, 1]
    win_hit_mask = (served_win >= win_low_90) & (
        served_win <= win_high_90
    )
    actual_win = (y_test == 0) | (y_test == 1)
    widths_per_category = [
        _width_summary(real_widths[:, category])
        for category in range(4)
    ]
    real_summary = {
        "n_test_maps": n_test,
        "point_in_band_0_90": {
            "per_category": [
                float(v) for v in point_in_band_categories
            ],
            "mean": float(np.mean(point_in_band_categories)),
            "map_winner": float(win_hit_mask.mean()),
        },
        "band_widths_0_90": {
            "per_category": widths_per_category,
            "overall": _width_summary(real_widths.ravel()),
        },
        "reliability_bins_0_90": _reliability_bins(
            served_win,
            win_low_90,
            win_high_90,
            actual_win,
        ),
        "persisted_replicates_match": persisted_match,
    }

    sim_mean_90 = sim_summary["0.90"]["mean"]
    sim_min_90 = float(np.min(cov_90_categories))
    c1_passed = (
        0.70 <= sim_mean_90 <= 0.98 and sim_min_90 >= 0.60
    )
    point_mean = real_summary["point_in_band_0_90"]["mean"]
    c2_passed = point_mean >= 0.70
    c3_all_finite = _models_finite(sim_models_list) and _models_finite(
        real_models
    )
    c3_passed = c3_all_finite
    gates = {
        "C1": {
            "passed": bool(c1_passed),
            "sim_mean_coverage_0_90": float(sim_mean_90),
            "sim_min_category_coverage_0_90": float(sim_min_90),
            "bounds": [0.70, 0.98],
            "category_floor": 0.60,
        },
        "C2": {
            "passed": bool(c2_passed),
            "mean_point_in_band_rate_0_90": float(point_mean),
            "floor": 0.70,
        },
        "C3": {
            "passed": bool(c3_passed),
            "all_replicates_finite": bool(c3_all_finite),
        },
    }
    passed = bool(c1_passed and c2_passed and c3_passed)
    report = {
        "artifact": "model_form_bootstrap_intervals_coverage",
        "schema": 1,
        "model_form": form_artifact["model_form"]["name"],
        "config": {
            "n_bootstrap_map": args.n_bootstrap_map,
            "bootstrap_seed": args.bootstrap_seed,
            "n_sim": args.n_sim,
            "sim_seed": args.sim_seed,
            "ci_level": 0.90,
        },
        "simulation": sim_summary,
        "real_held_out": real_summary,
        "gates": gates,
        "passed": passed,
        "context": (
            "Percentile bands from only 12 replicates under-cover "
            "their nominal level: a 5th-95th percentile band from 12 "
            "draws behaves like roughly an 80% band, so C1 near "
            "0.75-0.85 is expected. The 0.70 floor flags substantially "
            "too-narrow bands; the 0.98 ceiling flags vacuously wide "
            "bands."
        ),
    }
    artifact_path = version_dir / "bootstrap_intervals_report.json"
    _write_json_atomic(artifact_path, report)
    logger.info(
        "model-form bootstrap coverage for %s/%s (form %s, n_sim=%d): "
        "C1 sim_mean_0.90=%.4f min_cat=%.4f pass=%s; C2 "
        "point_in_band_0.90=%.4f pass=%s; C3 finite=%s pass=%s; "
        "passed=%s",
        output_dir,
        args.version,
        form_artifact["model_form"]["name"],
        args.n_sim,
        sim_mean_90,
        sim_min_90,
        c1_passed,
        point_mean,
        c2_passed,
        c3_all_finite,
        c3_passed,
        passed,
    )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the evaluate_bootstrap_intervals.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]`` (argparse's standard behavior). Passed
            through explicitly so tests can exercise the flags without
            touching the process-wide ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with eleven attributes: ``version``
        (``str``, the input/output subdirectory name, default
        ``"v1"``), ``output_dir`` (``str``, the parent directory the
        version subdirectory lives under, default ``"data"``), the two
        replicate counts ``n_bootstrap_map`` (``int``, default
        :data:`DEFAULT_N_BOOTSTRAP_MAP`) and ``n_bootstrap_series``
        (``int``, default :data:`DEFAULT_N_BOOTSTRAP_SERIES`), the two
        independent seeds ``bootstrap_seed`` (``int``, default
        :data:`DEFAULT_BOOTSTRAP_SEED`) and ``veto_seed`` (``int``,
        default :data:`DEFAULT_VETO_SEED`), the M31 sampling knob
        ``veto_n_samples`` (``int``, default
        :data:`DEFAULT_VETO_N_SAMPLES`), the interval level
        ``ci_level`` (``float``, default :data:`DEFAULT_CI_LEVEL`),
        and the M52 model-form simulation knobs ``n_sim`` (``int``,
        default :data:`DEFAULT_N_SIM`) and ``sim_seed`` (``int``,
        default :data:`DEFAULT_SIM_SEED`).
        Together they locate the five input tables, the three fitted
        model artifacts, and the output artifact
        ``<output_dir>/<version>/bootstrap_intervals_report.json``.

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior,
            e.g. an unknown flag or a non-int ``--n-bootstrap-map``).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the M36 bootstrap prediction-interval report: resample "
            "the train split at the match level (block bootstrap), "
            "refit the Stage-2 ordinal-logit map model per replicate, "
            "and propagate the replicate spread into per-map (4-way) and "
            "per-series (K-way scoreline) percentile intervals via the "
            "M31 veto-marginalized pipeline (veto rng held fixed across "
            "replicates — epistemic only, no structural variance); "
            "write bootstrap_intervals_report.json."
        )
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="input/output subdirectory name under --output-dir (default: v1)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "parent directory the version subdirectory lives under "
            "(default: data)"
        ),
    )
    parser.add_argument(
        "--n-bootstrap-map",
        type=int,
        default=DEFAULT_N_BOOTSTRAP_MAP,
        help=(
            "per-map bootstrap replicate count (default: "
            f"{DEFAULT_N_BOOTSTRAP_MAP} — a measured wall-clock choice "
            "on real v1 data: ~30s per replicate, so the per-map section "
            "lands around 6 minutes; raise for smoother percentile "
            "bands, lower for a faster run)"
        ),
    )
    parser.add_argument(
        "--n-bootstrap-series",
        type=int,
        default=DEFAULT_N_BOOTSTRAP_SERIES,
        help=(
            "per-series bootstrap replicate count (default: "
            f"{DEFAULT_N_BOOTSTRAP_SERIES} — a measured wall-clock "
            "choice: each replicate runs the full M31 pipeline over the "
            "15 v1 test series at --veto-n-samples, ~33s per pass at "
            "the default, so the series section lands around 7 minutes; "
            "raise for smoother percentile bands, lower for a faster "
            "run)"
        ),
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=(
            "seed for numpy.random.default_rng, driving the match-"
            "resampling draws (consumed sequentially: the per-map "
            "replicates first, then a fresh independent draw for the "
            f"series replicates; default: {DEFAULT_BOOTSTRAP_SEED})"
        ),
    )
    parser.add_argument(
        "--veto-seed",
        type=int,
        default=DEFAULT_VETO_SEED,
        help=(
            "seed reconstructed identically for every series-level M31 "
            "rng (never advanced across replicates), isolating the "
            f"epistemic component (default: {DEFAULT_VETO_SEED})"
        ),
    )
    parser.add_argument(
        "--veto-n-samples",
        type=int,
        default=DEFAULT_VETO_N_SAMPLES,
        help=(
            "M29 veto sequences sampled per series by the M31 pipeline "
            "for the nominal and every replicate series prediction "
            f"(default: {DEFAULT_VETO_N_SAMPLES} — a measured wall-clock "
            "choice: ~1.1s per sampled sequence per series on real v1 "
            "fitted models, and since the veto rng is fixed across "
            "replicates the same draws feed every replicate)"
        ),
    )
    parser.add_argument(
        "--ci-level",
        type=float,
        default=DEFAULT_CI_LEVEL,
        help=(
            "interval level in (0, 1): each per-category band spans the "
            f"middle ci_level fraction of the replicate distribution "
            f"(default: {DEFAULT_CI_LEVEL} — 5th/95th percentiles)"
        ),
    )
    parser.add_argument(
        "--n-sim",
        type=int,
        default=DEFAULT_N_SIM,
        help=(
            "model-form simulation-coverage simulation count "
            f"(default: {DEFAULT_N_SIM}; the real M52 run passes the "
            "item-11 S formula value)"
        ),
    )
    parser.add_argument(
        "--sim-seed",
        type=int,
        default=DEFAULT_SIM_SEED,
        help=(
            "seed for the model-form simulation default_rng "
            f"(default: {DEFAULT_SIM_SEED})"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the bootstrap prediction-interval report end to end.

    Logging is configured first so the summary line is visible from the
    CLI. After argument validation the optional ``model_form.json``
    sidecar is checked; when present the function delegates to
    :func:`_run_model_form_coverage` (the M52 simulation + real-held-out
    coverage report) and returns its result. Otherwise the three fitted
    model artifacts are loaded first
    (:func:`_load_fitted_models` — a missing artifact raises
    ``FileNotFoundError`` as the "run the training drivers first"
    signal), the five input tables are loaded for the requested version
    (matches/maps/labels/splits/player_map_stats via the
    ``drivers.evaluate`` helpers), the flag values are validated
    (positive replicate counts, ``ci_level`` in ``(0, 1)``), and then:

    1. **Nominal Stage-2 model.** ``models.ordinal_logit.fit`` over the
       full ``"train"`` split via
       :func:`drivers.training_data.assemble_design_matrix` — the point
       estimate every interval is centered informationally around
       (reported in the artifact even though the intervals are computed
       from the replicates).
    2. **Per-map section.** One
       :func:`drivers.training_data.assemble_bootstrap_design_matrix`
       draw + ``ordinal_logit.fit`` per ``--n-bootstrap-map`` replicate
       (all draws from the single ``--bootstrap-seed`` rng), each
       replicate's model scored on the held-out test-split maps via
       :func:`models.ordinal_logit.make_model_fn`, the per-category
       bands computed via
       :func:`evaluation.bootstrap_intervals.replicate_matrix_intervals`,
       and each map's ``n_games_backing`` computed via
       :func:`_games_backing_for_map` (M36 plan assumption 9).
    3. **Per-series section.** A **fresh independent** draw of
       ``--n-bootstrap-series`` more replicate models from the same
       bootstrap rng (decision 6), then the nominal model and every
       series replicate's Stage-2 closure scored through the full M31
       pipeline via :func:`_series_scoreline_vectors` (each with a
       freshly reconstructed ``--veto-seed`` rng — the fixed-veto-rng
       mechanism; each series' ``series_stage`` is resolved from
       ``matches_df`` inside ``make_series_model_fn`` (M47.1e; a Bo5
       Grand Final samples A A A B A B)), the per-category K-way bands
       computed per series, and each series' actual played maps'
       ``n_games_backing`` values attached (list-aligned with the
       series' played-map list).

    The combined report (``interval_definition`` caveat string, the
    ``config`` block with the replicate counts / convergence counts /
    seeds / knobs, the ``per_map`` list and the ``series`` list) is
    written as
    ``<output_dir>/<version>/bootstrap_intervals_report.json``
    (``json.dumps(..., indent=2, sort_keys=True)`` plus a trailing
    newline), and a one-line summary is logged: the per-map and
    per-series map/series counts, the replicate counts with their
    converged counts, and the mean per-category interval width across
    maps and across series (the headline finding).

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` after either the v1 report run or the model-form coverage
            run. There is no nonzero exit-code path: the hard failures
            are raises that propagate to the caller, matching the rest
            of ``drivers/``'s doctrine.

    Raises:
        FileNotFoundError: If any of the three fitted model artifacts
            or any of the five input tables does not exist for the
            requested version (i.e. the training drivers /
            ``materialize.py`` / ``splits.py`` / ``labels.py`` have not
            been run for it) — propagated unchanged as a clear "run the
            prerequisite first" signal.
        ValueError: If ``model_form.json`` exists but fails schema
            validation (propagated from
            :func:`drivers.evaluate.load_model_form_artifact`); if
            ``n_bootstrap_map`` / ``n_bootstrap_series`` / ``n_sim``
            are not positive or ``ci_level`` is not in ``(0, 1)``; if
            the model-form temperature artifact is stale; if a valid
            persisted model-form replicate file disagrees with the
            refit real replicates; if the
            test split's held-out map/series set is empty (from the
            harness); if a replicate fit's label vector is empty or a
            feature computation fails (from
            :func:`drivers.training_data.assemble_bootstrap_design_matrix`
            / ``models.ordinal_logit.fit``); if the M31 pipeline rejects
            any input (propagated from
            :mod:`evaluation.veto_marginalized_series`); or if the
            interval helpers reject malformed replicate collections
            (from :mod:`evaluation.bootstrap_intervals`).
        KeyError: If any input table or model artifact lacks a required
            column/key (propagated from the pure functions /
            ``from_dict`` calls).
        OSError / TypeError: If the artifact cannot be written
            (propagated from ``json.dumps`` / ``Path.write_text``).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.n_bootstrap_map < 1:
        raise ValueError(
            f"--n-bootstrap-map must be a positive integer, got "
            f"{args.n_bootstrap_map}"
        )
    if args.n_bootstrap_series < 1:
        raise ValueError(
            f"--n-bootstrap-series must be a positive integer, got "
            f"{args.n_bootstrap_series}"
        )
    if not (0.0 < args.ci_level < 1.0):
        raise ValueError(
            f"--ci-level must be strictly between 0 and 1, got "
            f"{args.ci_level}"
        )

    if args.n_sim < 1:
        raise ValueError(
            f"--n-sim must be a positive integer, got {args.n_sim}"
        )
    output_dir = Path(args.output_dir)
    form_artifact = evaluate.load_model_form_artifact(
        output_dir, args.version
    )
    if form_artifact is not None:
        return _run_model_form_coverage(args, output_dir, form_artifact)
    _ordinal_model, ban_model, pick_model = _load_fitted_models(
        output_dir, args.version
    )

    matches_df = evaluate.load_feature_matches_table(output_dir, args.version)
    maps_df = evaluate.load_maps_table(output_dir, args.version)
    labels_df = evaluate.load_labels_table(output_dir, args.version)
    splits_df = evaluate.load_splits_table(output_dir, args.version)
    player_map_stats_df = evaluate.load_player_map_stats_table(
        output_dir, args.version
    )

    # The fixed Stage-1 predictors (decision 1): loaded once, reused
    # unchanged by the nominal and every bootstrap replicate.
    predictor_fn_by_action = {
        "ban": conditional_logit_ban.make_veto_step_predictor_fn(ban_model),
        "pick": conditional_logit_pick.make_veto_step_predictor_fn(pick_model),
    }

    # Step 1: the nominal Stage-2 model over the full train split.
    X_nominal, y_nominal = training_data.assemble_design_matrix(
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        player_map_stats_df,
        split="train",
    )
    nominal_model = ordinal_logit.fit(X_nominal, y_nominal)
    nominal_map_fn = ordinal_logit.make_model_fn(
        nominal_model, player_map_stats_df
    )

    # The one bootstrap rng, consumed sequentially (decision 6): first
    # the per-map replicates' draws, then a fresh independent draw for
    # the series replicates.
    bootstrap_rng = np.random.default_rng(args.bootstrap_seed)

    # Step 2: the per-map section.
    held_out_maps = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df, split="test"
    )
    map_rows = list(held_out_maps.itertuples(index=False))
    nominal_map_vectors = [
        _map_four_way_vector(nominal_map_fn, row, matches_df, maps_df)
        for row in map_rows
    ]

    map_replicate_models: list = []
    for _ in range(args.n_bootstrap_map):
        X_boot, y_boot = training_data.assemble_bootstrap_design_matrix(
            matches_df,
            maps_df,
            labels_df,
            splits_df,
            player_map_stats_df,
            bootstrap_rng,
        )
        map_replicate_models.append(ordinal_logit.fit(X_boot, y_boot))
    n_map_converged = sum(
        int(model.converged) for model in map_replicate_models
    )

    # (n_replicates, n_maps, 4) replicate probability tensor.
    replicate_map_tensor = np.zeros(
        (args.n_bootstrap_map, len(map_rows), 4), dtype=float
    )
    for r, model in enumerate(map_replicate_models):
        map_fn = ordinal_logit.make_model_fn(model, player_map_stats_df)
        for c, row in enumerate(map_rows):
            replicate_map_tensor[r, c, :] = _map_four_way_vector(
                map_fn, row, matches_df, maps_df
            )

    per_map: list[dict] = []
    for c, row in enumerate(map_rows):
        intervals = bootstrap_intervals.replicate_matrix_intervals(
            replicate_map_tensor[:, c, :], ci_level=args.ci_level
        )
        per_map.append(
            {
                "match_id": row.match_id,
                "map_index": int(row.map_index),
                "date": row.date,
                "team1_id": row.team1_id,
                "team2_id": row.team2_id,
                "map_name": row.map_name,
                "outcome_ordinal": int(row.outcome_ordinal),
                "nominal": nominal_map_vectors[c],
                "interval_low": [lo for lo, _hi in intervals],
                "interval_high": [hi for _lo, hi in intervals],
                "n_games_backing": _games_backing_for_map(
                    row.team1_id,
                    row.team2_id,
                    row.map_name,
                    row.date,
                    matches_df,
                    maps_df,
                ),
            }
        )

    # Step 3: the per-series section.
    held_out_series = series_evaluation.build_held_out_series(
        matches_df, maps_df, splits_df, split="test"
    )
    series_rows = list(held_out_series.itertuples(index=False))

    # A fresh independent draw of series replicate models (decision 6),
    # continuing the sequential consumption of the bootstrap rng.
    series_replicate_models: list = []
    for _ in range(args.n_bootstrap_series):
        X_boot, y_boot = training_data.assemble_bootstrap_design_matrix(
            matches_df,
            maps_df,
            labels_df,
            splits_df,
            player_map_stats_df,
            bootstrap_rng,
        )
        series_replicate_models.append(ordinal_logit.fit(X_boot, y_boot))
    n_series_converged = sum(
        int(model.converged) for model in series_replicate_models
    )

    # Nominal + every series replicate, each with a freshly
    # reconstructed veto rng (the fixed-veto-rng mechanism).
    nominal_series_vectors = _series_scoreline_vectors(
        held_out_series,
        matches_df,
        maps_df,
        nominal_map_fn,
        predictor_fn_by_action,
        args.veto_n_samples,
        args.veto_seed,
    )
    series_replicate_vectors: list[list[list[float]]] = []
    for model in series_replicate_models:
        map_fn = ordinal_logit.make_model_fn(model, player_map_stats_df)
        series_replicate_vectors.append(
            _series_scoreline_vectors(
                held_out_series,
                matches_df,
                maps_df,
                map_fn,
                predictor_fn_by_action,
                args.veto_n_samples,
                args.veto_seed,
            )
        )

    # The actual played maps per held-out series, in play order, for the
    # per-map n_games_backing list (M36 plan assumption 9).
    maps_by_match: dict = {
        match_id: group.sort_values("map_index")
        for match_id, group in maps_df.groupby("match_id", sort=True)
    }

    series: list[dict] = []
    for s, row in enumerate(series_rows):
        intervals = bootstrap_intervals.replicate_matrix_intervals(
            np.asarray(
                [vectors[s] for vectors in series_replicate_vectors],
                dtype=float,
            ),
            ci_level=args.ci_level,
        )
        played = maps_by_match.get(row.match_id)
        played_maps = [m.map_name for m in played.itertuples(index=False)]
        backing = [
            _games_backing_for_map(
                row.team1_id,
                row.team2_id,
                map_name,
                row.date,
                matches_df,
                maps_df,
            )
            for map_name in played_maps
        ]
        series.append(
            {
                "match_id": row.match_id,
                "date": row.date,
                "team1_id": row.team1_id,
                "team2_id": row.team2_id,
                "best_of": row.best_of,
                "best_of_int": int(row.best_of_int),
                "a_wins": int(row.a_wins),
                "b_wins": int(row.b_wins),
                "outcome_index": int(row.outcome_index),
                "nominal": nominal_series_vectors[s],
                "interval_low": [lo for lo, _hi in intervals],
                "interval_high": [hi for _lo, hi in intervals],
                "played_maps": played_maps,
                "n_games_backing": backing,
            }
        )

    report = {
        "interval_definition": (
            "independent per-category percentile bands "
            "(marginal, NOT a joint simplex credible region): each "
            "category's band is the [low_percentile, high_percentile] "
            "of that category's probability across the bootstrap "
            "replicates, computed independently per category"
        ),
        "config": {
            "n_bootstrap_map": args.n_bootstrap_map,
            "n_bootstrap_series": args.n_bootstrap_series,
            "n_bootstrap_map_converged": n_map_converged,
            "n_bootstrap_series_converged": n_series_converged,
            "bootstrap_seed": args.bootstrap_seed,
            "veto_seed": args.veto_seed,
            "veto_n_samples": args.veto_n_samples,
            "ci_level": args.ci_level,
        },
        "per_map": per_map,
        "series": series,
    }

    artifact_path = (
        output_dir / args.version / "bootstrap_intervals_report.json"
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # One-line summary: the headline finding is the mean per-category
    # interval width (mean of hi - lo over categories) across maps and
    # across series.
    mean_map_width = float(
        np.mean(
            [
                hi - lo
                for entry in per_map
                for lo, hi in zip(
                    entry["interval_low"], entry["interval_high"]
                )
            ]
        )
    )
    mean_series_width = float(
        np.mean(
            [
                hi - lo
                for entry in series
                for lo, hi in zip(
                    entry["interval_low"], entry["interval_high"]
                )
            ]
        )
    )
    logger.info(
        "bootstrap intervals on %d held-out test-split maps and %d "
        "series (%s/%s, n_bootstrap_map=%d/%d converged, "
        "n_bootstrap_series=%d/%d converged, bootstrap_seed=%d "
        "veto_seed=%d veto_n_samples=%d ci_level=%.2f): mean per-category "
        "interval width %.4f per map, %.4f per series",
        len(per_map),
        len(series),
        output_dir,
        args.version,
        args.n_bootstrap_map,
        n_map_converged,
        args.n_bootstrap_series,
        n_series_converged,
        args.bootstrap_seed,
        args.veto_seed,
        args.veto_n_samples,
        args.ci_level,
        mean_map_width,
        mean_series_width,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
