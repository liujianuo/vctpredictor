"""P5/P18 export driver: build the presentation artifact from fixtures.

Reads the fixture list — by default the scraped
``<output-dir>/<version>/upcoming_fixtures.json`` written by
:mod:`drivers.scrape_fixtures` (P18's resolver swap), or any D2-shaped
file via ``--fixtures`` (e.g. the hand-maintained repo-root
``fixtures.json``) — builds **one**
:class:`drivers.predict.Predictor`, calls
``predict(...)`` once per fixture, runs the P2–P4 derivation and
reshaping over each result, assembles each
:class:`presentation.contract.Fixture` and the top-level
:class:`presentation.contract.Artifact`, validates the whole thing
against P1's JSON Schema, and writes it atomically to
``<output-dir>/<version>/predictions.json`` (D16). The exported file is
the §6 wire shape: one top-level object with the twelve required
``Artifact`` keys (v6 adds ``events`` and ``home`` and the per-record
event identity keys; v7 adds ``display_levels`` and the per-record
``data_backing`` / ``veto_impact`` keys), one self-contained
per-fixture record under
``fixtures``, and one completed-match record per in-scope result under
``results`` (P33). The event index is display-only metadata derived
fail-soft from ``--tracked-events`` plus the dataset version's config
scope; registry problems log WARNINGs and never abort the export.

**The one-library-call-per-fixture shape (§5.1).** One ``Predictor`` is
constructed once (so the materialised tables and fitted artifacts load
once), then each fixture is predicted, derived, reshaped and assembled
independently: :func:`presentation.reshape.reshape_fixture_core` (P3) →
:func:`presentation.leverage.compute_map_leverage` (P4) → the P5-owned
identity keys → :func:`build_artifact` → :func:`write_artifact`. There
is no per-fixture ``Predictor`` rebuild and no retained result list
beyond the assembled fixtures themselves (D12's ``intervals_present``
is a running OR inside the loop).

**Two library-vs-CLI traps this driver must not fall into (§5.1/§14).**

- It must **not** call :func:`drivers.predict.make_top_vetos_fn` (the
  standalone M39.2 factory): that path performs no D10 auto-load, so
  its per-veto ``per_map`` intervals are always null — silently
  dropping every interval from the ranked listing while the overall
  result still carries them.
- It must **not** use :func:`drivers.predict.Predictor`'s CLI
  ``--stream`` JSONL mode: that would force a pointless
  dataclass→JSON→dict round-trip (``PredictionResult.to_dict`` then
  re-parse) just to feed the reshapers, which consume the dataclasses
  directly.

**Design note D36 — site version split.** ``--site-version`` defaults
to ``--version``. The site version supplies the output
``predictions.json`` path and the ``forecast_log.jsonl`` and
``results_archive.json`` reads; the dataset version supplies the
``Predictor``, all tables, ``model_provenance.json``,
``metrics_summary.json``, the default fixtures path and
``dataset_version``. With the default value behaviour is unchanged.

**Design note D37 — null-interval log level (M52 update).** On a
model-form version (``model_form.json`` present) the null-interval
count is logged at INFO with "model-form version: bootstrap intervals
are not produced" when no
``model_form_bootstrap_replicates.json`` file exists; when that file
exists but intervals are still null (stale fingerprint or soft
suppression) it is logged at WARNING naming
``train_bootstrap_replicates.py``. v1 keeps D19.

**``map_pool``, ``event_name`` and ``bootstrap_models`` (D10/P17b,
task 134 D2).**
Every call is ``predictor.predict(team_a, team_b, best_of,
fixture_pool, as_of_iso, top_n=args.top_n, event_name=spec.event,
series_stage=spec.series_stage)`` —
``fixture_pool`` is the era pool covering the fixture's
``scheduled_at`` UTC calendar date (resolved by
:func:`fixture_map_pool` from the config loaded once before the
loop), **not** the as-of date's era: upcoming fixtures scheduled after
a rotation are vetoed over the new era's pool while the export still
runs before the rotation date. ``event_name`` is each fixture's own
``event`` (so a
future fixture resolves its ``event_stage`` and veto opponent through
``drivers.predict``'s pending-placeholder path, P17b),
``series_stage`` is the fixture's optional vlr stage label (M47.1d:
a Bo5 Grand Final uses the A A A B A B actor order), and
``bootstrap_models`` is never passed, so
:class:`drivers.predict.Predictor`'s ``None`` default triggers the D10
auto-load of ``ordinal_bootstrap_replicates.json``.
``n_samples``/``seed``/``ci_level`` are construction knobs;
``top_n`` and ``event_name`` are per-call knobs (D10/P17b).

**Failure taxonomy (D13/D14, the inverse of ``predict.py``'s policy).**

- **Fatal, before any fixture** (propagate unchanged): anything raised
  while reading the fixtures file at file level (a missing file's
  ``FileNotFoundError`` — for the default path, prefixed with an ERROR
  hint naming ``python -m drivers.scrape_fixtures`` — or a malformed
  top level's :class:`FixtureFileError`), loading ``matches.parquet``,
  or constructing the ``Predictor`` — the D10 staleness guard
  ``ValueError``, the temperature/base guard ``ValueError``, a missing
  fitted artifact's ``FileNotFoundError``.
- **Per-fixture** (logged at ERROR with the match id, excluded, loop
  continues): an invalid fixture record (:class:`InvalidFixtureError`),
  a team id absent from the name map (D7, the §4.2 case —
  :class:`presentation.reshape.UnknownTeamError`, a ``ValueError``
  subclass), and ``ValueError`` / ``KeyError`` /
  :class:`utils.config.ConfigError` raised out of ``predict()`` /
  ``reshape_*`` / ``compute_map_leverage`` for that fixture.
- **Never caught**: ``TypeError``, ``AttributeError`` and everything
  else — programming errors, not data failures; swallowing them
  per-fixture would ship a silently thin artifact.

  The caught tuple is :data:`PER_FIXTURE_ERRORS`.

- **Branding is fail-soft**: a missing or malformed
  ``team_branding.json`` or overrides file logs a WARNING/INFO and
  continues with null identities / neutral colours; it never aborts the
  export. Only programming errors (e.g. ``TypeError``) propagate.

- **Threshold abort**: when ``failed / attempted > --max-failure-fraction``
  (strictly greater; default 0.5 tolerates exactly half) the run raises
  :class:`ExportAbortedError` **before** validation/write, so nothing
  is written (§5.3). ``attempted == 0`` (empty or fully-past list) is
  **not** an abort — it writes a valid artifact with ``"fixtures":
  []``, decision H's off-season state.

**Prerequisite tables/artifacts.** ``matches.parquet``,
``maps.parquet``, ``player_map_stats.parquet`` and the four fitted
``*_model.json`` artifacts for the requested version (i.e.
``materialize.py`` and the four training drivers have been run); the
optional ``ordinal_bootstrap_replicates.json`` is auto-loaded when
present (D10). ``model_provenance.json`` is read softly (D17) via
:func:`drivers.model_provenance.read_model_version`.

**Decision I's two version fields.** ``dataset_version`` is the
``--version`` flag verbatim; ``model_version`` is the sidecar's
``git_sha`` (or ``"unstamped"``), never the export's own ``HEAD``.

**Future-fixture prediction (P17b).** :func:`export_fixtures` passes
each fixture's ``event`` string through as ``event_name``, so a
genuinely future fixture (no ``matches`` row dated exactly the run's
``as_of`` involving either team) is predicted end to end: ``drivers.
predict`` appends a per-call placeholder "pending" match row so the
two exact-date lookups — the Stage-2 ``event_stage`` feature and the
Stage-1 veto opponent resolution — each find exactly one row. The
placeholder is dated exactly ``as_of`` and is invisible to every
strict ``<`` as-of history feature, so no leakage is introduced (the
proof is ``tests/test_predict_pending.py``'s invariance test). The
``event`` string must contain a parseable ``Stage N`` token (the real
corpus' ``event_name`` shape, e.g. ``"VCT 2026: EMEA Stage 2"``); a
non-Stage event raises ``ValueError`` out of ``predict()``, which the
D13 per-fixture policy catches and logs — a per-fixture failure, not a
new rule (P17b D6). D8 still shares one ``as_of`` across every
fixture in a run.

**Scraped-fixture default (P18).** The default fixture source is the
scraped ``<output-dir>/<version>/upcoming_fixtures.json`` written by
:mod:`drivers.scrape_fixtures` (the resolver swap, D25); ``--fixtures``
is an explicit path override for any D2-shaped file. The decision-H
past-drop stays in :func:`read_fixtures` (D26) — P17 returns raw
fixtures and the reader filters, so a played match never survives the
swap. Under task 124's default ``--unknown-team-policy cold_start``
(D2/D3/D5/D6), a team id with no rows in ``matches.parquet`` is
forecast cold-start using the fixture's scraped side name (counted in
``cold_start``); ``--unknown-team-policy exclude`` drops such fixtures
as non-failures (counted in ``excluded_unknown_team`` and removed from
``attempted``); an unknown id with no scraped name still counts toward
``--max-failure-fraction`` (D27). Task 124 D4's all-unknown guard
replaces D27's protection under the new default: when at least
``ALL_UNKNOWN_GUARD_MIN_TEAMS`` distinct fixture team ids appear and
none is in the name map, ``main()`` raises ``ExportAbortedError``
before the fixture loop, so a scraper that parses team ids wrongly
cannot ship cold-start forecasts or ``"fixtures": []``. The reader
logs the file's ``scraped_at`` when present (D28), and a missing
default file is fatal with an ERROR hint naming
``python -m drivers.scrape_fixtures`` before the ``FileNotFoundError``
propagates unchanged.

**Exit codes.** ``0`` — always. The hard failures are raises instead,
mirroring the rest of ``drivers/``'s raise-for-invariant-break
doctrine.

**Observability (P6).** Three diagnostics, all emitted as log lines and
never written into the artifact (§8):

- **Timing.** ``main()`` times the run end to end and the single
  ``Predictor`` construction; :func:`export_fixtures` times each
  fixture's ``predict()`` call and its ``build_fixture`` assembly and
  logs one INFO line per successful fixture plus an aggregate line.
  These are the driver's own honest boundaries: the M31 sampling, the
  ranked-entry construction and the ``n_games_backing`` feature
  lookups all happen *inside one* ``predict()`` call, so the driver
  cannot time them separately. That inner split is measured
  out-of-band with ``cProfile`` against the unmodified
  ``drivers/predict.py`` (decision E forbids editing it) — no
  profiling code or flag ships here.
- **Null-interval counting** (:func:`count_null_interval_maps`, D19):
  counts a fixture's overall ``per_map`` entries whose
  ``interval_low`` and ``interval_high`` are both ``None``. Reported
  at WARNING (naming ``train_bootstrap_replicates.py`` as the fix)
  when the count is nonzero, else INFO (D19); for a model-form version
  without a replicate file it is logged at INFO instead, and with a
  replicate file present (stale) at WARNING naming
  ``train_bootstrap_replicates.py`` (D37).
- **Coverage diagnostic** (:func:`coverage_diagnostic`, D20): the §8
  reconciliation gap between the coverage-weighted average of the
  ranked entries' ``p_a_wins_series`` and the overall value, logged at
  INFO per fixture and never displayed or exported. No threshold
  constant exists (D21) — a human reads the line.

**Design decisions D1–D24 (recorded here, do not silently change).**

- **D1.** Two modules, not one: this module owns the export;
  ``drivers/model_provenance.py`` owns the sidecar's filename, keys,
  reader and writer (P22 needs an invocable entry point; burying the
  stamping CLI inside this ``main()`` would couple them).
- **D2.** ``fixtures.json`` is a top-level object with one required
  ``"fixtures"`` key holding a list of records, so P17/P18 can add
  file-level metadata without a shape change. Each record requires
  exactly six non-empty-string keys (``match_id``, ``event``,
  ``scheduled_at``, ``best_of``, ``team_a_id``, ``team_b_id``);
  unknown extra keys are ignored (P17 may carry its own fields
  through), while a *missing* required key is an error.
- **D3.** ``best_of`` is the ``"Bo<N>"`` string; ``best_of_int`` is
  derived via the public :data:`BEST_OF_MAP_COUNT` (an unknown value is
  a per-record validation error, not a ``KeyError``).
- **D4.** Fixture identity is P5-owned and assembled at exactly one
  dict-literal site (:func:`build_fixture`): seven keys from P3 + one
  from P4 + eight from P5 (the seven identity keys plus ``status``) =
  the sixteen the schema requires.
- **D5.** ``bo5_unvalidated = (best_of_int == 5)`` — every Bo5 carries
  the flag, no Bo1/Bo3 does; it is deliberately not wired to a corpus
  count (see assumption A3).
- **D5b.** The embedded ``metrics`` summary is only shipped when it
  describes the live model design: the summary's optional
  ``map_model_form`` (``None`` when absent) is compared with the
  ``model_form.json`` sidecar's ``model_form.name`` (``None`` when the
  sidecar is absent; loaded once, earlier, and reused by the D37
  null-interval log). On a mismatch the export logs a WARNING naming
  both and ships ``metrics = {}`` — absent, not wrong; on a match the
  behaviour is unchanged (the log-only ``model_version`` warning stays).
  v1 (no sidecar, no key) is unchanged.
- **D6.** Team names come from ``matches.parquet`` loaded once via
  ``evaluate.load_matches_table`` → ``reshape.build_team_name_map``,
  beside the single ``Predictor`` construction (one extra read of a
  small table, not a reach into the predictor's closed-over frame).
- **D7.** Unknown teams are pre-flighted before ``predict()``:
  membership of both ids in the name map is checked first, so the
  §4.2 exclusion does not pay the ~45s predict call; the
  ``UnknownTeamError`` handler stays as the backstop for ids appearing
  only inside a veto sequence.
- **D8.** One timestamp for everything: a timezone-naive UTC
  ``datetime`` computed once in ``main()``, whose
  ``isoformat(timespec="seconds")`` is the ``as_of_date`` of every
  ``predict()`` call, the artifact's ``generated_at`` and decision H's
  drop reference (naive UTC because the corpus ``date`` column is naive
  UTC and ``utils.asof`` rejects tz-aware values).
- **D9.** Decision H: a fixture with ``scheduled_at < as_of`` (strictly)
  is dropped in the fixture **reader**, not the loop, so P18's scraped
  list inherits it; a fixture scheduled exactly at ``as_of`` is kept;
  the comparison is on parsed ``datetime``s, never strings; dropped
  fixtures are logged as a count and do **not** count toward the
  failure fraction.
- **D10.** ``map_pool`` (the fixture's scheduled-date era pool,
  resolved by :func:`fixture_map_pool`) and ``top_n`` are per-call;
  the rest are construction knobs. ``bootstrap_models`` is never
  passed (the D10 auto-load must run).
- **D11.** ``knobs`` mirrors the four flags read back off the parsed
  args (self-describing-artifact rule).
- **D12.** ``intervals_present`` is OR-ed across fixtures over each
  result's overall ``per_map`` (ranked entries agree, G5); zero
  exported fixtures ⇒ ``False``.
- **D13.** The failure taxonomy above (see :data:`PER_FIXTURE_ERRORS`).
- **D14.** The threshold abort above (:class:`ExportAbortedError`).
- **D15.** Atomic write: validate before any bytes touch disk; mkstemp
  in the target directory; ``os.replace``; ``finally`` cleanup of the
  temp file if the replace never happened; on any raise the
  pre-existing artifact is untouched.
- **D16.** Output path ``<output-dir>/<version>/predictions.json``; no
  ``--out-path`` flag.
- **D17.** ``model_version`` from the decision-I sidecar via
  :func:`drivers.model_provenance.read_model_version` (soft
  ``"unstamped"`` + WARNING); the export's own ``HEAD`` is never used.
- **D18.** The sidecar's stamping CLI lives in
  ``drivers/model_provenance.py`` with honest-but-overridable defaults
  (``--git-sha`` → current ``HEAD``, ``--trained-at`` → naive-UTC now,
  ``--drivers`` → the five training drivers); P22 passes all three
  explicitly.
- **D19.** Null-interval counting runs over a fixture's *overall*
  ``per_map`` only (never the ranked entries): a record is counted
  when both ``interval_low`` and ``interval_high`` are ``None``,
  reported at WARNING (naming ``train_bootstrap_replicates.py``)
  when the count is nonzero, else INFO.
- **D20.** The §8 coverage diagnostic (:func:`coverage_diagnostic`)
  computes ``mass``, ``weighted``, ``overall`` and ``gap`` over the
  ranked entries; zero ``mass`` returns ``None`` (never a
  ``ZeroDivisionError``, never a fabricated ``0.0`` gap).
- **D21.** No gap-threshold constant exists: the diagnostic is logged
  for a human to read, not compared against a programmatic limit.
- **D22.** The summary line is extended append-only: the five
  pre-existing fields keep their text and order, with
  ``null_interval_maps``, ``predict_seconds`` and ``elapsed_seconds``
  appended after ``dataset_version``.
- **D23.** The driver's timing boundaries (P6): ``main()`` times the
  run end to end and the single ``Predictor`` construction;
  :func:`export_fixtures` times each fixture's ``predict()`` call and
  its ``build_fixture`` assembly (one INFO line per successful fixture
  plus an aggregate line). The M31 sampling, ranked-entry construction
  and ``n_games_backing`` feature lookups all happen inside one
  ``predict()`` call, so they are not timed separately here.
- **D24.** Timing tests assert structure only: that the log lines
  exist, are emitted the right number of times, and carry parseable
  non-negative numbers. No test asserts a wall-clock duration, a
  threshold, or an ordering of durations.
- **D25.** The default fixture source is the scraped
  ``<output-dir>/<version>/upcoming_fixtures.json`` written by
  :mod:`drivers.scrape_fixtures`; ``--fixtures`` is an explicit path
  override, and :func:`default_fixtures_path` is the single resolution
  rule.
- **D26.** The decision-H past-drop stays in :func:`read_fixtures`
  (D9), not the resolver: P17 returns raw fixtures and the reader
  filters, so the swap replaces the *source*, never the filter.
- **D27.** Unknown-team exclusions (D7) keep counting toward
  ``--max-failure-fraction``: a scraper parsing team ids wrongly would
  fail every fixture as "unknown" and silently ship an empty artifact.
- **D28.** ``read_fixtures`` logs the file's ``scraped_at`` (one INFO
  line) when present and a non-empty string, and a missing default
  file is fatal with an ERROR hint naming
  ``python -m drivers.scrape_fixtures`` before the unchanged
  ``FileNotFoundError`` propagates.
- **D29.** Results scope: a completed match is exported when its
  ``match_id`` has at least one forecast-log entry or its ``event_name``
  is listed in config's ``results_scope.event_names``; the section is
  strictly validated by :func:`presentation.results.load_results_scope`
  (an empty list is allowed; only logged matches are then in scope).
- **D30.** Lazy table loading: the forecast log is read and the scope
  is loaded/selected first; ``maps.parquet`` and
  ``veto_actions.parquet`` are loaded only when at least one match id
  is in scope, so tests and runs with nothing in scope need no result
  tables.
- **D31.** Result degradation (D14 of the plan): each built record is
  validated with :func:`presentation.contract.validate_completed_fixture`.
  Any forecast-side failure (selection, forecast build/validation,
  comparison, or the frozen-``outcome_order`` check) or a validation
  failure while a forecast is present logs WARNING with the match id,
  rebuilds with the forecast forced off and reason
  ``"forecast_invalid"``, then validates again; a record that still
  fails, or a ``ValueError``/``KeyError`` building the result, logs
  ERROR, increments ``results_failed`` and is excluded.
  ``results_failed`` does not count toward ``--max-failure-fraction``.
- **D32.** Results are computed before the upcoming fixture loop; any
  upcoming spec whose ``match_id`` is in the results set is dropped
  with one INFO line and is not counted as attempted for the failure
  fraction, so ``/match/<id>/`` stays unambiguous.
- **D33.** The abbreviation map comes from
  ``evaluation.veto_evaluation.TEAM_ABBREVIATION_TO_ID`` (passed as a
  plain mapping into the pure builder); ``drivers/`` may import
  ``evaluation/``, ``presentation/`` may not, and
  ``verify_team_abbreviation_map`` is never called (it raises on
  unknown international tags).
- **D34.** The committed results archive
  (``<output-dir>/<version>/results_archive.json``, read-only here) is
  authoritative for its match ids: CI never has the ``world2026``
  tables, so those ids are always built from the archive's frozen rows,
  abbreviation maps and team names, and are removed from the
  version-table selection before maps/veto are lazily loaded. The
  archive is never written by the export.
- **D35.** Forecast selection falls back to retrospective schema-2
  entries via :func:`presentation.forecast_log.result_forecast_for`
  (live pre-match entry first, then the last retrospective entry whose
  cutoff precedes the match), so retrospective Champions matches carry
  ``forecast_kind == "retrospective"`` with no contract change.
- **D38.** Team identity (contract v5, P39b): after the fixture loop
  and results are built and the D14 threshold check passes, ``main()``
  loads the site's ``team_branding.json`` and the hand-edited
  ``--branding-overrides`` file (default
  ``<repo>/team_branding_overrides.json``) through
  :mod:`presentation.branding`, resolves logos under ``--logo-root``
  (default ``<repo>/web/public``), and brands both ``fixtures`` and
  ``result_records`` before :func:`build_artifact`. Branding is
  fail-soft and never aborts for data problems (a missing/malformed
  branding file logs a WARNING and every team ships null tag/logo and
  neutral colours; a malformed override is skipped with a WARNING);
  programming errors still propagate. The summary line appends
  ``branded_teams`` / ``neutral_teams`` / ``colour_clashes`` after the
  existing fields (D22-style append-only).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

from jsonschema.exceptions import ValidationError

from drivers import cold_start_priors as cold_start_priors_driver
from drivers import (
    evaluate,
    identity_keys,
    model_provenance,
    predict,
    scrape_fixtures,
)
from drivers.append_forecast_log import FORECAST_LOG_FILENAME
from evaluation import veto_evaluation
from presentation import (
    branding,
    contract,
    derived,
    events,
    forecast_log,
    levels,
    leverage,
    metrics,
    narrative,
    reshape,
    results,
    results_archive,
)
from utils import asof
from utils.config import Config, ConfigError, load_config
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# D3: the fixed best_of -> played-map-count lookup. Public because it
# is the fifth independent "Bo<N>"-parsing duplicate the repo already
# flags as a future housekeeping item; predict.py's own
# _BEST_OF_MAP_COUNT is private and must not be imported.
BEST_OF_MAP_COUNT = {"Bo1": 1, "Bo3": 3, "Bo5": 5}

# D16: the exported artifact's filename under <output-dir>/<version>/.
ARTIFACT_FILENAME = "predictions.json"
PRE_DEBUT_IDENTITIES_FILENAME = "pre_debut_identities.json"
COLD_START_PRIORS_FILENAME = "cold_start_priors.json"

# D38: repo-root defaults for the hand-edited overrides file and the
# site public root that holds logos/.
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BRANDING_OVERRIDES = REPO_ROOT / "team_branding_overrides.json"
DEFAULT_LOGO_ROOT = REPO_ROOT / "web" / "public"
BRANDING_FILENAME = "team_branding.json"

# P41a: repo-root event registry read fail-soft for display metadata
# (event ids, kind, region, season, tracked status); --tracked-events
# overrides it.
DEFAULT_TRACKED_EVENTS = REPO_ROOT / "tracked_events.json"

# D25: the export's default fixture source is the scraped
# <output-dir>/<version>/upcoming_fixtures.json written by
# drivers.scrape_fixtures (P18's resolver swap); --fixtures overrides.
def default_fixtures_path(output_dir, version) -> Path:
    """Return the export's default fixture-file path for a version.

    Resolves to the scraped upcoming-fixture file P17 writes:
    ``<output-dir>/<version>/upcoming_fixtures.json``, keyed by the
    same ``--output-dir``/``--version`` pair as
    :mod:`drivers.scrape_fixtures`, so a single ``--version`` threads
    through both drivers (D25/P18).

    Args:
        output_dir: The ``--output-dir`` value (path-like).
        version: The ``--version`` value naming the dataset
            subdirectory.

    Returns:
        A :class:`pathlib.Path` resolving to the default fixture file.

    Raises:
        Nothing; pure path construction.
    """
    filename = scrape_fixtures.UPCOMING_FIXTURES_FILENAME
    return Path(output_dir) / version / filename


# D14: abort only on a *majority* failure by default (a couple of
# unknown teams in a fixture list still produce an artifact).
DEFAULT_MAX_FAILURE_FRACTION = 0.5

# Task 124 D3: the two --unknown-team-policy choices.
UNKNOWN_TEAM_POLICIES = ("cold_start", "exclude")

# Task 124 D4: the all-unknown scraper guard fires when at least this
# many distinct team ids appear and none of them is in the name map.
ALL_UNKNOWN_GUARD_MIN_TEAMS = 4

# D13: the one reviewable line holding the per-fixture failure policy —
# ValueError (incl. UnknownTeamError) / KeyError / ConfigError are data
# failures; TypeError / AttributeError and everything else are
# programming errors and are never swallowed.
PER_FIXTURE_ERRORS = (ValueError, KeyError, ConfigError)


class InvalidFixtureError(ValueError):
    """Raised when a single fixture record fails D2/D3 validation.

    One bad *record* (a missing required key, a blank value, an unknown
    ``best_of``, an unparseable or timezone-aware ``scheduled_at``), as
    opposed to a bad *file* (:class:`FixtureFileError`).

    Raised by:
        :func:`parse_fixture_record`.

    Caught by:
        :func:`read_fixtures`, which logs the record at ERROR, counts
        it toward the invalid-record stats, and continues with the next
        record (D13's per-fixture policy — a bad record never crashes
        the whole export).
    """


class FixtureFileError(ValueError):
    """Raised when the fixtures *file itself* cannot be parsed or shaped.

    A file-level problem — unparseable JSON, a non-object top level, a
    missing ``"fixtures"`` key, or a non-list ``"fixtures"`` value — as
    opposed to one bad record (:class:`InvalidFixtureError`).

    Raised by:
        :func:`read_fixtures`.

    Caught by:
        Nobody — it propagates unchanged out of ``main()`` (D13's
        "fatal, before any fixture" policy). A missing file raises
        ``FileNotFoundError`` instead (the repo's "create the file
        first" signal), which also propagates unchanged.
    """


class ExportAbortedError(RuntimeError):
    """Raised when too many attempted fixtures failed to predict (D14).

    ``failed / attempted > --max-failure-fraction`` after the fixture
    loop and before validation/write, so **nothing is written** — a
    systematic failure stays loud instead of producing a thin artifact
    (§5.3). ``attempted == 0`` (empty or fully-past list) is *not* an
    abort: it writes a valid ``"fixtures": []`` artifact.

    Raised by:
        :func:`main` after :func:`export_fixtures` returns.

    Caught by:
        Nobody — it propagates unchanged. The caller should fix the
        failing fixtures (or lower ``--max-failure-fraction`` only if
        the failures are expected) and re-run.
    """


@dataclass(frozen=True)
class FixtureSpec:
    """One parsed, validated fixture record (six D2 keys + derived map count).

    ``scheduled_at`` keeps the *original ISO string* (stripped), emitted
    verbatim on the wire rather than re-serialized from a parsed
    ``datetime``, while ``best_of_int`` is the derived played-map count
    (D3). ``team_a_id``/``team_b_id`` are the stable ``team_id``
    strings ``predict()`` consumes.

    Attributes:
        match_id: The fixture's match id (non-empty string).
        event: The event display string (non-empty string).
        scheduled_at: The fixture's scheduled start time as the
            original (stripped) ISO-8601 string.
        best_of: The series length as a ``"Bo<N>"`` string (one of
            ``"Bo1"``/``"Bo3"``/``"Bo5"``).
        best_of_int: The parsed map count (``1``/``3``/``5``).
        team_a_id: Team A's stable ``team_id`` string.
        team_b_id: Team B's stable ``team_id`` string.
        series_stage: The fixture's whitespace-normalised vlr
            series-stage label, or ``None`` when absent (M47.1d).
        team_a_name: Team A's scraped display name (stripped), or
            ``None`` when absent or blank (task 124 D2; an optional
            extra, never an invalid-record error).
        team_b_name: Team B's scraped display name (stripped), or
            ``None`` when absent or blank (task 124 D2; an optional
            extra, never an invalid-record error).
    """

    match_id: str
    event: str
    scheduled_at: str
    best_of: str
    best_of_int: int
    team_a_id: str
    team_b_id: str
    series_stage: str | None = None
    team_a_name: str | None = None
    team_b_name: str | None = None


@dataclass(frozen=True)
class FixtureReadStats:
    """The per-run tallies produced by :func:`read_fixtures`.

    Carried back to ``main()`` so the summary line and D14's abort
    arithmetic can be computed without a second pass over the records.

    Attributes:
        n_records: The total number of records in the ``"fixtures"``
            list (before any drop/validation filtering).
        n_dropped_past: How many valid records decision H dropped
            because ``scheduled_at < as_of`` (these do **not** count
            toward the failure fraction, D13/D14).
        n_invalid: How many records failed D2/D3 validation (these
            *do* count toward the failure fraction, D14).
        invalid_ids: The match ids of the invalid records (or the
            placeholder ``"<unreadable>"`` where the id itself was
            missing/blank), for the log.
    """

    n_records: int
    n_dropped_past: int
    n_invalid: int
    invalid_ids: tuple[str, ...]


def parse_fixture_record(record) -> FixtureSpec:
    """Parse and validate one fixture record into a :class:`FixtureSpec`.

    Enforces D2/D3 on a single record: it must be a JSON object with
    all six required keys present, each a non-empty string after
    ``strip()``; ``best_of`` must map through :data:`BEST_OF_MAP_COUNT`
    (an unknown value raises naming the three legal values); and
    ``scheduled_at`` must parse via ``datetime.fromisoformat`` and be
    timezone-naive (``utils.asof`` rejects tz-aware values downstream,
    so catching it here gives the better message). The optional
    ``series_stage`` key is read when present: absent or ``null`` means
    ``None``, a string is whitespace-normalised (blank becomes
    ``None``), and any other type fails (M47.1d). The optional
    ``team_a_name``/``team_b_name`` extras are read softly (task 124
    D2): a non-blank ``str`` is kept stripped, and anything else
    (missing, ``None``, non-string, blank) becomes ``None`` and is
    never an invalid-record error. Unknown extra keys are ignored (D2
    — P17's scraper may carry its own fields through). Every violation
    raises :class:`InvalidFixtureError` with the offending
    ``match_id`` in the message when it is readable.

    Args:
        record: One element of the ``"fixtures"`` list (a JSON object).

    Returns:
        A :class:`FixtureSpec` with the six stripped string fields,
        the derived ``best_of_int``, the optional normalised
        ``series_stage`` and the optional scraped
        ``team_a_name``/``team_b_name`` (or ``None``).

    Raises:
        InvalidFixtureError: For a non-object record, a missing
            required key, a blank/non-string value, an unknown
            ``best_of``, an unparseable ``scheduled_at``, a
            timezone-aware ``scheduled_at``, or a ``series_stage`` that
            is neither a string nor ``null``.
    """
    if not isinstance(record, dict):
        raise InvalidFixtureError(
            f"fixture record must be a JSON object, got "
            f"{type(record).__name__}"
        )
    raw_match_id = record.get("match_id")
    match_id = (
        raw_match_id.strip()
        if isinstance(raw_match_id, str) and raw_match_id.strip()
        else None
    )

    def _fail(message: str) -> InvalidFixtureError:
        """Build a prefixed :class:`InvalidFixtureError` for one record.

        Returns (rather than raises) the exception object, so the
        caller can ``raise _fail(...)`` and the message carries the
        record's ``match_id`` whenever it was readable. The prefix is
        ``fixture <match_id>`` in that case and ``fixture record``
        otherwise; ``match_id`` is the enclosing function's local, so
        the prefix reflects whatever was parsed from this record.

        Args:
            message: The record-specific failure description (already
                human-readable, e.g. "missing required key(s)").

        Returns:
            An :class:`InvalidFixtureError` with the prefixed message,
            ready to be raised by the caller.

        Raises:
            Nothing.
        """
        if match_id is not None:
            return InvalidFixtureError(f"fixture {match_id!r}: {message}")
        return InvalidFixtureError(f"fixture record: {message}")

    required = (
        "match_id",
        "event",
        "scheduled_at",
        "best_of",
        "team_a_id",
        "team_b_id",
    )
    missing = [key for key in required if key not in record]
    if missing:
        raise _fail(f"missing required key(s): {sorted(missing)}")

    values: dict[str, str] = {}
    for key in required:
        value = record[key]
        if not isinstance(value, str) or not value.strip():
            raise _fail(
                f"key {key!r} must be a non-empty string, got {value!r}"
            )
        values[key] = value.strip()

    best_of_int = BEST_OF_MAP_COUNT.get(values["best_of"])
    if best_of_int is None:
        raise _fail(
            f"best_of {values['best_of']!r} is not one of "
            f"{sorted(BEST_OF_MAP_COUNT)}"
        )

    scheduled = values["scheduled_at"]
    try:
        parsed = datetime.fromisoformat(scheduled)
    except ValueError as exc:
        raise _fail(
            f"scheduled_at {scheduled!r} is not an ISO-8601 datetime: "
            f"{exc}"
        ) from exc
    if parsed.tzinfo is not None:
        raise _fail(
            f"scheduled_at {scheduled!r} is timezone-aware; "
            "scheduled_at must be a naive datetime"
        )

    raw_stage = record.get("series_stage")
    if raw_stage is None:
        series_stage = None
    elif isinstance(raw_stage, str):
        series_stage = " ".join(raw_stage.split()) or None
    else:
        raise _fail(
            f"key 'series_stage' must be a string or null, "
            f"got {raw_stage!r}"
        )

    scraped_names: dict[str, str | None] = {}
    for key in ("team_a_name", "team_b_name"):
        raw_name = record.get(key)
        if isinstance(raw_name, str) and raw_name.strip():
            scraped_names[key] = raw_name.strip()
        else:
            scraped_names[key] = None

    return FixtureSpec(
        match_id=values["match_id"],
        event=values["event"],
        scheduled_at=scheduled,
        best_of=values["best_of"],
        best_of_int=best_of_int,
        team_a_id=values["team_a_id"],
        team_b_id=values["team_b_id"],
        series_stage=series_stage,
        team_a_name=scraped_names["team_a_name"],
        team_b_name=scraped_names["team_b_name"],
    )


def _match_id_for_log(record) -> str:
    """Extract a readable match id from a (possibly malformed) record.

    Used by :func:`read_fixtures` to populate
    :attr:`FixtureReadStats.invalid_ids` without re-raising or
    depending on the record being valid. A missing, non-string or blank
    ``match_id`` yields the placeholder ``"<unreadable>"`` so the log
    still names *something*.

    Args:
        record: The raw (possibly malformed) fixture record.

    Returns:
        The stripped ``match_id`` string when present and non-blank,
        otherwise ``"<unreadable>"``.

    Raises:
        Nothing.
    """
    if isinstance(record, dict):
        value = record.get("match_id")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "<unreadable>"


def read_fixtures(
    path, as_of: datetime
) -> tuple[list[FixtureSpec], FixtureReadStats]:
    """Read, validate and past-drop the fixture list for one run.

    Reads and parses a D2-shaped fixtures file (the scraped
    ``upcoming_fixtures.json`` by default, or any file via
    ``--fixtures``); file-level problems raise
    :class:`FixtureFileError` (except ``FileNotFoundError``, which
    propagates unchanged as the repo's "create the file first"
    signal). When the top level carries a non-empty string
    ``scraped_at`` (P17's file), one INFO line logs it (D28); any
    other value is ignored, never fatal. It then iterates the
    ``"fixtures"`` records, collecting
    each :class:`InvalidFixtureError` into the returned stats rather
    than raising (each invalid record is logged at ERROR), and applies
    decision H's past-drop (D9): a record whose parsed ``scheduled_at``
    is strictly before ``as_of`` is dropped and counted (logged at INFO
    as a count), while a record scheduled exactly at ``as_of`` is kept.
    The surviving specs are returned in file order.

    Args:
        path: The fixtures JSON file path (e.g.
            ``"upcoming_fixtures.json"`` or ``"fixtures.json"``).
        as_of: The run's as-of cutoff (D8) as a naive ``datetime``;
            a fixture is dropped iff its parsed ``scheduled_at`` is
            strictly less than this.

    Returns:
        A ``(specs, stats)`` tuple: ``specs`` is the kept
        :class:`FixtureSpec` list in file order (past-dropped and
        invalid records removed); ``stats`` is the
        :class:`FixtureReadStats` tally.

    Raises:
        FileNotFoundError: If the fixtures file does not exist —
            propagated unchanged (the repo's "create the file first"
            signal), never wrapped.
        FixtureFileError: If the file cannot be read (``OSError``) or
            decoded (``json.JSONDecodeError``), or if the top level is
            not an object, the ``"fixtures"`` key is missing, or the
            ``"fixtures"`` value is not a list.
    """
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise FixtureFileError(
            f"could not read fixtures file {path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise FixtureFileError(
            f"fixtures file root must be a JSON object, got "
            f"{type(raw).__name__}"
        )
    if "fixtures" not in raw:
        raise FixtureFileError(
            'fixtures file is missing the required "fixtures" key'
        )
    records = raw["fixtures"]
    if not isinstance(records, list):
        raise FixtureFileError(
            f'fixtures file "fixtures" must be a list, got '
            f"{type(records).__name__}"
        )

    scraped_at = raw.get("scraped_at")
    if isinstance(scraped_at, str) and scraped_at:
        logger.info("fixtures file %s scraped_at=%s", path, scraped_at)

    specs: list[FixtureSpec] = []
    invalid_ids: list[str] = []
    dropped = 0
    for record in records:
        try:
            spec = parse_fixture_record(record)
        except InvalidFixtureError as exc:
            invalid_ids.append(_match_id_for_log(record))
            logger.error("excluding invalid fixture record: %s", exc)
            continue
        scheduled = datetime.fromisoformat(spec.scheduled_at)
        if scheduled < as_of:
            dropped += 1
            continue
        specs.append(spec)

    if dropped:
        logger.info(
            "dropped %d past fixture(s) (scheduled_at < as_of %s)",
            dropped,
            as_of.isoformat(timespec="seconds"),
        )

    return specs, FixtureReadStats(
        n_records=len(records),
        n_dropped_past=dropped,
        n_invalid=len(invalid_ids),
        invalid_ids=tuple(invalid_ids),
    )


def load_event_catalog(
    tracked_events_path,
    dataset_version: str,
    *,
    config_path=None,
) -> events.EventCatalog:
    """Build the v6 event catalog for one dataset version.

    Reads the tracked-events registry fail-soft via
    :func:`presentation.events.load_tracked_events` (missing or
    malformed registry files only log WARNINGs) and merges it with the
    dataset version's config scope events from
    ``utils.config.load_config(config_path).event_scopes`` (none when
    the version has no scope). Registry entries win on conflicting
    fields, scope entries fill only missing fields.

    Args:
        tracked_events_path: Path to the ``tracked_events.json``
            registry.
        dataset_version: The dataset version whose ``event_scopes``
            entry supplies additional events (e.g. ``"world"`` lists
            Valorant Champions 2026 as id 2766).
        config_path: Optional explicit ``config.json`` path; ``None``
            uses :func:`utils.config.load_config`'s default repo-root
            config.

    Returns:
        The merged :class:`presentation.events.EventCatalog`.

    Raises:
        ConfigError: If the config file is missing or malformed
            (propagated from :func:`utils.config.load_config`; the
            export already requires config.json, so this is fatal).
    """
    registry = events.load_tracked_events(tracked_events_path)
    config = load_config(config_path)
    scope = config.event_scopes.get(dataset_version)
    scope_events = []
    if scope is not None:
        scope_events = [
            {"id": event.id, "name": event.name, "region": event.region}
            for event in scope.events
        ]
    return events.build_event_catalog(registry, scope_events)


def build_fixture(
    result,
    spec: FixtureSpec,
    team_names: Mapping[str, str],
    *,
    thresholds: narrative.NarrativeThresholds | None = None,
) -> contract.Fixture:
    """Assemble one fixture's full twenty-one-key wire record (D4).

    The single site where a :class:`presentation.contract.Fixture` is
    built: the seven P3-owned keys from
    :func:`presentation.reshape.reshape_fixture_core` (``team_a``,
    ``team_b``, ``outcome_order``, ``scoreline_labels``, ``overall``,
    ``top_vetos``, ``coverage_mass``), the one P4-owned key
    ``map_leverage`` from
    :func:`presentation.leverage.compute_map_leverage`, the seven
    P5-owned identity keys (``match_id``, ``event``, ``scheduled_at``,
    ``best_of``, ``best_of_int``, ``bo5_unvalidated`` per D5, and
    ``status: "upcoming"``), the P20-owned ``narrative`` from
    :func:`presentation.narrative.build_narrative`, and the two v7
    display keys (``veto_impact`` derived provisionally from the
    overall ``mean_band_width`` and ``data_backing: None``).

    The narrative is built **last**, over the assembled twenty-key
    dict, so it is a pure function of the exact numbers the page shows
    (D2). The event-identity keys carry provisional values
    (``event_id: None``, the name-derived fallback ``event_key``, and
    ``in_home_window: False``) so per-record validation stays valid
    before one :func:`presentation.events.apply_event_index` pass
    fills the final values in :func:`build_artifact`; the single
    :func:`presentation.levels.apply_display_levels` pass fills the
    final ``data_backing`` there too.

    Args:
        result: The top-level
            :class:`drivers.predict.PredictionResult` for the fixture.
        spec: The parsed :class:`FixtureSpec` supplying the identity
            keys and the derived ``best_of_int``.
        team_names: The ``team_id → display name`` mapping (see
            :func:`presentation.reshape.build_team_name_map`).
        thresholds: The validated
            :class:`presentation.narrative.NarrativeThresholds`, or
            ``None`` to load them once via
            :func:`presentation.narrative.load_thresholds` (the
            default, so existing three-argument callers keep working).

    Returns:
        The assembled :class:`presentation.contract.Fixture` dict with
        exactly the twenty-one schema-required keys and a non-empty
        ``narrative``.

    Raises:
        UnknownTeamError: If a team id (fixture-level or inside a veto
            sequence) is absent from ``team_names`` — propagated
            unchanged from :func:`presentation.reshape.reshape_fixture_core`
            (a ``ValueError`` subclass, hence covered by
            :data:`PER_FIXTURE_ERRORS`).
        ValueError: If the top-level result's ``veto_sensitivity`` is
            ``None``, a ranked entry's ``outcome_order`` mismatches the
            hoisted copy, or the overall ``mean_band_width`` is not a
            finite non-negative number (propagated from
            :func:`presentation.levels.veto_impact_level`).
        AttributeError: Propagated unchanged from the reshaping helpers
            for a malformed action record (never caught — D13).
        ConfigError: If ``thresholds`` is ``None`` and the config file
            is missing or malformed — propagated unchanged from
            :func:`presentation.narrative.load_thresholds`.
    """
    fixture = {
        **reshape.reshape_fixture_core(
            result, spec.team_a_id, spec.team_b_id, team_names
        ),
        "match_id": spec.match_id,
        "event": spec.event,
        "event_id": None,
        "event_key": events.fallback_event_key(spec.event),
        "in_home_window": False,
        "scheduled_at": spec.scheduled_at,
        "best_of": spec.best_of,
        "best_of_int": spec.best_of_int,
        "bo5_unvalidated": spec.best_of_int == 5,
        "status": "upcoming",
        "map_leverage": leverage.compute_map_leverage(result.top_vetos),
    }
    fixture["veto_impact"] = levels.veto_impact_level(
        fixture["overall"]["veto_sensitivity"]["mean_band_width"]
    )
    fixture["data_backing"] = None
    if thresholds is None:
        thresholds = narrative.load_thresholds()
    fixture["narrative"] = narrative.build_narrative(fixture, thresholds)
    return fixture


def count_null_interval_maps(per_map: Sequence[contract.PerMap]) -> int:
    """Count the ``per_map`` entries whose intervals are both ``None`` (D19).

    §4.3's soft-missing case — the replicate artifact was never trained
    — shows up as per-map records carrying null intervals. This counts
    exactly those records over the fixture's *overall* ``per_map``
    only (D19): the ranked entries inherit the same closed-over
    bootstrap models (G5), so counting them too would multiply the
    same fact by ``top_n`` without adding information. A record is
    counted only when **both** ``interval_low`` and ``interval_high``
    are ``None``; a record with one band populated and the other
    ``None`` is malformed data and is *not* counted here (the D19 rule
    is strictly both-null).

    Args:
        per_map: The reshaped :class:`presentation.contract.PerMap`
            entries of one fixture's overall result
            (``fixture["overall"]["per_map"]``).

    Returns:
        The ``int`` count of entries where ``interval_low`` and
        ``interval_high`` are both ``None`` (``0`` for an empty
        sequence).

    Raises:
        KeyError: If an entry lacks the ``interval_low`` or
            ``interval_high`` key — propagated unchanged from the
            subscript, signalling a malformed fixture.
        TypeError: If an entry is not a subscriptable mapping (e.g. a
            non-dict object) — propagated unchanged from the
            subscript.
    """
    return sum(
        1
        for entry in per_map
        if entry["interval_low"] is None and entry["interval_high"] is None
    )


@dataclass(frozen=True)
class CoverageDiagnostic:
    """The §8 reconciliation numbers for one fixture (D20/D21).

    Computed by :func:`coverage_diagnostic` over the reshaped
    :class:`presentation.contract.Fixture` dict: the coverage-weighted
    average of the ranked entries' ``p_a_wins_series`` compared
    against the fixture's overall value. Diagnostic only — it never
    enters the artifact and is never displayed (§8), and there is no
    gap-threshold constant (D21).

    Attributes:
        mass: The summed ``veto_probability`` over the fixture's
            ``top_vetos`` listing — recomputed inside
            :func:`coverage_diagnostic` from the same entries it
            weights, so the diagnostic is self-contained. Equals
            ``fixture["coverage_mass"]`` by construction (D20).
        weighted: The coverage-weighted average of the ranked
            entries' ``p_a_wins_series`` —
            ``Σ (veto_probability × p_a_wins_series) / mass``.
        overall: The fixture's overall ``p_a_wins_series``
            (``fixture["overall"]["p_a_wins_series"]``), the baseline
            the weighted average is compared against.
        gap: ``weighted - overall`` — a large gap at high ``mass``
            indicates a real inconsistency between the sampled M31
            and exact M30 paths (§8).
    """

    mass: float
    weighted: float
    overall: float
    gap: float


def coverage_diagnostic(
    fixture: contract.Fixture,
) -> CoverageDiagnostic | None:
    """Compute the §8 coverage diagnostic for one fixture (D20).

    Implements D20's formula exactly, over the already-reshaped
    :class:`presentation.contract.Fixture` dict:

    .. code-block:: text

        mass     = Σ_i entry_i.veto_probability
        weighted = ( Σ_i entry_i.veto_probability × entry_i.p_a_wins_series
                   ) / mass
        gap      = weighted − overall.p_a_wins_series

    ``mass`` is recomputed from the same ranked entries it weights (so
    the helper is self-contained); by construction it equals
    ``fixture["coverage_mass"]``, and tests assert that equality rather
    than reading the key. When ``mass == 0.0`` (an empty listing, or
    an all-zero-probability listing) the helper returns ``None`` and
    the caller logs a single INFO noting the fixture had no coverage —
    never a ``ZeroDivisionError`` and never a fabricated ``0.0`` gap.
    The result is diagnostic only: it is never displayed and never
    exported (§8).

    Args:
        fixture: The reshaped :class:`presentation.contract.Fixture`
            dict (one entry of the artifact's ``fixtures`` list),
            carrying ``top_vetos`` (each with ``veto_probability`` and
            ``p_a_wins_series``) and ``overall.p_a_wins_series``.

    Returns:
        A :class:`CoverageDiagnostic` with the computed ``mass``,
        ``weighted``, ``overall`` and ``gap``, or ``None`` when the
        summed mass is ``0.0``.

    Raises:
        KeyError: If a ranked entry lacks ``veto_probability`` or
            ``p_a_wins_series``, or the fixture lacks
            ``overall.p_a_wins_series`` / ``top_vetos`` — propagated
            unchanged from the subscript, signalling a malformed
            fixture.
        TypeError: If a ranked entry is not a mapping or the summed
            probability is not numeric — propagated unchanged from the
            subscript / ``float`` conversion.
    """
    entries = fixture["top_vetos"]
    mass = sum(float(entry["veto_probability"]) for entry in entries)
    if mass == 0.0:
        return None
    weighted = sum(
        float(entry["veto_probability"]) * float(entry["p_a_wins_series"])
        for entry in entries
    ) / mass
    overall = float(fixture["overall"]["p_a_wins_series"])
    return CoverageDiagnostic(
        mass=mass,
        weighted=weighted,
        overall=overall,
        gap=weighted - overall,
    )


def _slice_by_match(df, match_id: str):
    """Return one match's slice of a result table.

    Args:
        df: A maps or veto-actions DataFrame.
        match_id: The match id to select (string form).

    Returns:
        The rows whose string ``match_id`` equals ``match_id``, or an
        empty slice when the table is empty or lacks a ``match_id``
        column.

    Raises:
        Nothing.
    """
    if len(df) > 0 and "match_id" in df.columns:
        return df[df["match_id"].astype(str) == match_id]
    return df.iloc[0:0]


def _build_result_record(
    match_id,
    row,
    maps_slice,
    veto_slice,
    entries,
    team_names,
    abbreviation_to_id,
    counts,
) -> contract.CompletedFixture | None:
    """Build, validate and count one completed-match record (D31).

    Shared by the version-table and archive paths of
    :func:`export_results`: builds the record with
    :func:`presentation.results.build_completed_fixture`, validates it,
    degrades a forecast-side failure to ``forecast_invalid`` (D14),
    logs and counts a remaining failure, and otherwise updates
    ``counts``. The log messages and counting behaviour are unchanged
    from the pre-P32 version-table loop.

    Args:
        match_id: The match id string being built.
        row: The match row dict (with ``scheduled_at_iso``), or
            ``None`` to record a missing-row failure.
        maps_slice: That match's maps-table slice.
        veto_slice: That match's veto-table slice.
        entries: The parsed forecast-log entries.
        team_names: The ``team_id -> display name`` mapping to use.
        abbreviation_to_id: The per-match veto tag -> team id mapping.
        counts: The mutable result counts dict updated in place.

    Returns:
        The validated completed-fixture dict, or ``None`` when the
        record failed and was counted as ``results_failed``.

    Raises:
        Nothing; every failure is logged and counted.
    """
    try:
        if row is None:
            raise ValueError(
                f"selected match_id {match_id!r} has no matches row"
            )
        try:
            record = results.build_completed_fixture(
                row,
                maps_slice,
                veto_slice,
                entries,
                team_names,
                abbreviation_to_id,
            )
            try:
                contract.validate_completed_fixture(record)
            except ValidationError as exc:
                if record["forecast"] is None:
                    raise
                raise results.ForecastInvalidError(str(exc)) from exc
        except results.ForecastInvalidError as exc:
            logger.warning(
                "completed match %s has an invalid forecast (%s); "
                "re-exporting with forecast_invalid",
                match_id,
                exc,
            )
            record = results.build_completed_fixture(
                row,
                maps_slice,
                veto_slice,
                entries,
                team_names,
                abbreviation_to_id,
                force_no_forecast_reason="forecast_invalid",
            )
            contract.validate_completed_fixture(record)
    except (ValidationError, ValueError, KeyError) as exc:
        counts["results_failed"] += 1
        logger.error("excluding result %s: %s", match_id, exc)
        return None
    counts["results"] += 1
    if record["forecast"] is None:
        counts["results_no_forecast"] += 1
    return record


def export_results(
    matches_df,
    team_names: Mapping[str, str],
    *,
    output_dir,
    version: str,
    site_version: str | None = None,
) -> tuple[list[contract.CompletedFixture], dict[str, int]]:
    """Build the completed-match results for an export (P33/D5/D14).

    Reads the forecast log at
    ``<output_dir>/<site_version>/forecast_log.jsonl`` first (a
    malformed log raises, fatal, matching
    :mod:`drivers.append_forecast_log`), then reads the optional
    committed results archive at
    ``<output_dir>/<site_version>/results_archive.json`` (a malformed
    file raises, fatal). The archive is authoritative for its match ids
    (D34): those ids are removed from the version-table selection, so
    maps/parquet and veto_actions.parquet are lazily loaded only when at
    least one non-archived id is in scope. Each in-scope id is built
    through :func:`_build_result_record`, which applies the D14
    ``forecast_invalid`` degradation and failure exclusion; archived
    ids use the archive's frozen rows, team names and abbreviation map,
    while version-table ids keep the pre-existing behaviour. Returned
    records are sorted newest first via
    :func:`presentation.results.sort_results`.

    Args:
        matches_df: The materialised matches table.
        team_names: The ``team_id -> display name`` mapping.
        output_dir: The parent directory holding the version subdirectory
            (keyword-only).
        version: The dataset version subdirectory name (keyword-only);
            supplies the maps and veto tables.
        site_version: The site directory name for the forecast log and
            results archive (keyword-only); ``None`` means ``version``.

    Returns:
        A ``(records, counts)`` tuple where ``records`` is the sorted
        list of valid :class:`presentation.contract.CompletedFixture`
        dicts and ``counts`` is
        ``{"results": int, "results_no_forecast": int,
        "results_failed": int}``.

    Raises:
        ValueError: If the forecast log or results archive is malformed
            (propagated from :func:`presentation.forecast_log.read_log`
            / :func:`presentation.results_archive.read_archive`), or the
            matches table lacks required columns (via
            :func:`utils.asof.require_columns`).
        ConfigError: If the ``results_scope`` config section is missing
            or malformed (propagated from
            :func:`presentation.results.load_results_scope`).
        FileNotFoundError: If maps/veto tables are needed (some
            non-archived id is in scope) and missing (propagated from
            ``evaluate``).
    """
    version_dir = Path(output_dir) / (
        site_version if site_version is not None else version
    )
    counts = {
        "results": 0,
        "results_no_forecast": 0,
        "results_failed": 0,
    }
    log_path = version_dir / FORECAST_LOG_FILENAME
    entries = forecast_log.read_log(log_path)
    archive = results_archive.read_archive(
        version_dir / results_archive.ARCHIVE_FILENAME
    )
    archive_ids = set(archive.match_ids) if archive is not None else set()
    event_names = results.load_results_scope()
    selected_ids = results.select_result_match_ids(
        matches_df, entries, event_names
    )
    match_ids = [
        match_id
        for match_id in selected_ids
        if match_id not in archive_ids
    ]
    version_records: list[contract.CompletedFixture] = []
    if match_ids:
        asof.require_columns(
            matches_df,
            (
                "match_id",
                "event_name",
                "date",
                "team1_id",
                "team2_id",
                "team1_score",
                "team2_score",
                "best_of",
            ),
            "matches_df",
        )
        id_set = set(match_ids)
        candidate_mask = matches_df["match_id"].astype(str).isin(id_set)
        candidate_df = matches_df[candidate_mask]
        parsed_dates = asof.parse_date_column(candidate_df["date"])
        rows_by_id: dict[str, dict] = {}
        for (_, row), parsed in zip(
            candidate_df.iterrows(), parsed_dates
        ):
            row_dict = row.to_dict()
            row_dict["scheduled_at_iso"] = parsed.isoformat(
                timespec="seconds"
            )
            rows_by_id.setdefault(str(row["match_id"]), row_dict)
        maps_df = evaluate.load_maps_table(Path(output_dir), version)
        veto_df = evaluate.load_veto_actions_table(
            Path(output_dir), version
        )
        for match_id in match_ids:
            record = _build_result_record(
                match_id,
                rows_by_id.get(match_id),
                _slice_by_match(maps_df, match_id),
                _slice_by_match(veto_df, match_id),
                entries,
                team_names,
                veto_evaluation.TEAM_ABBREVIATION_TO_ID,
                counts,
            )
            if record is not None:
                version_records.append(record)
    archive_records: list[contract.CompletedFixture] = []
    if archive is not None:
        parsed_archive_dates = asof.parse_date_column(
            archive.matches_df["date"]
        )
        archive_rows_by_id: dict[str, dict] = {}
        for (_, row), parsed in zip(
            archive.matches_df.iterrows(), parsed_archive_dates
        ):
            row_dict = row.to_dict()
            row_dict["scheduled_at_iso"] = parsed.isoformat(
                timespec="seconds"
            )
            archive_rows_by_id.setdefault(
                str(row["match_id"]), row_dict
            )
        archive_team_names = reshape.build_team_name_map(
            archive.matches_df
        )
        for match_id in archive.match_ids:
            record = _build_result_record(
                match_id,
                archive_rows_by_id.get(match_id),
                _slice_by_match(archive.maps_df, match_id),
                _slice_by_match(archive.veto_df, match_id),
                entries,
                archive_team_names,
                archive.abbreviation_to_id.get(match_id, {}),
                counts,
            )
            if record is not None:
                archive_records.append(record)
    return results.sort_results(version_records + archive_records), counts


def fixture_map_pool(spec: FixtureSpec, era_config: Config) -> list[str]:
    """Resolve a fixture's veto pool from its scheduled-date era.

    Task 134 D2: an upcoming fixture's veto pool is the pool of the era
    covering the fixture's ``scheduled_at`` UTC calendar date, not the
    export's as-of date, so a fixture scheduled after a pool rotation
    is vetoed over the new pool even while the export runs before the
    rotation date.

    Args:
        spec: The :class:`FixtureSpec` whose ``scheduled_at`` ISO
            string decides the era. A naive value is read as UTC; an
            aware value is converted to UTC by
            :meth:`utils.config.Config.era_as_of`.
        era_config: The loaded :class:`utils.config.Config` whose eras
            are searched.

    Returns:
        A new ``list`` of map names of the covering era's pool, in
        config order.

    Raises:
        ValueError: If ``spec.scheduled_at`` is not a valid ISO-8601
            datetime (propagated from :func:`datetime.fromisoformat`).
        ConfigError: If no configured era covers the fixture's UTC
            calendar date (propagated from
            :meth:`utils.config.Config.era_as_of`).
    """
    scheduled = datetime.fromisoformat(spec.scheduled_at)
    return list(era_config.era_as_of(scheduled).map_pool)


def _remap_result_veto_teams(
    result: predict.PredictionResult,
    key_to_page: Mapping[str, str],
) -> predict.PredictionResult:
    """Rewrite veto-step keys back to fixture page ids (M55a).

    The predictor maps a fixture side's page id to its identity feature
    key before simulating the veto, so with a pre-debut override the
    returned veto actions carry the override key (``<page>@predebut``
    or a carried-over identity key) rather than the fixture's stable
    page id. This walks the greedy sequence and every ranked entry's
    fixed sequence and replaces any acting team present in
    ``key_to_page`` with its page id, leaving the decider
    (``team is None``) and all other fields untouched.

    Args:
        result: The predictor's
            :class:`drivers.predict.PredictionResult` for one fixture.
        key_to_page: A ``feature key -> page id`` mapping for the
            fixture's overridden sides.

    Returns:
        A new :class:`drivers.predict.PredictionResult` with remapped
        veto actions. With an empty mapping, ``result`` is returned
        unchanged.

    Raises:
        AttributeError: If an action lacks a ``team`` attribute
            (propagated from the attribute access on a malformed
            action; the dataclasses always provide it).
    """
    if not key_to_page:
        return result

    def remap_action(action):
        """Return one veto action with its team key mapped to a page id.

        Args:
            action: One veto step object carrying a ``team`` attribute.

        Returns:
            The original action when its team is ``None`` or not in
            ``key_to_page``, otherwise a copy with the mapped page id.

        Raises:
            AttributeError: If ``action`` lacks a ``team`` attribute.
        """
        team = action.team
        if team is None:
            return action
        page = key_to_page.get(team)
        if page is None or page == team:
            return action
        return replace(action, team=page)

    def remap_actions(actions):
        """Return a tuple of veto actions with teams remapped.

        Args:
            actions: The veto sequence to remap.

        Returns:
            A tuple of actions with each non-decider ``team`` mapped
            through ``key_to_page``.

        Raises:
            AttributeError: Propagated from :func:`remap_action` for a
                malformed action.
        """
        return tuple(remap_action(action) for action in actions)

    top_vetos = tuple(
        replace(
            entry,
            result=replace(
                entry.result,
                predicted_veto=remap_actions(
                    entry.result.predicted_veto
                ),
            ),
        )
        for entry in result.top_vetos
    )
    return replace(
        result,
        predicted_veto=remap_actions(result.predicted_veto),
        top_vetos=top_vetos,
    )


def export_fixtures(
    predictor,
    specs: Sequence[FixtureSpec],
    team_names: Mapping[str, str],
    *,
    as_of_iso: str,
    top_n: int,
    timings: dict[str, float] | None = None,
    thresholds: narrative.NarrativeThresholds | None = None,
    unknown_team_policy: str = "cold_start",
    counts: dict | None = None,
    era_config: Config | None = None,
    pre_debut_overrides: Mapping[str, str] | None = None,
) -> tuple[list[contract.Fixture], int, bool]:
    """Run the per-fixture predict → derive → reshape → assemble loop.

    For each kept spec, in file order: pre-flights team membership
    (task 124 D2/D3). Under ``exclude``, any fixture with an id
    missing from ``team_names`` is dropped (INFO log, counted in
    ``excluded_unknown_team``, not a failure). Under ``cold_start``
    (the default), a missing id is forecast at cold start using the
    fixture's scraped name for that side (one INFO log per fixture,
    counted in ``cold_start`` after a successful append); an unknown
    id without a scraped name raises :class:`UnknownTeamError`, which
    the per-fixture handler counts as a failure (D27's protection for
    that shape). The per-fixture names map is rebuilt for cold-start
    fixtures and ``team_names`` is never mutated. Each fixture then calls
    ``predictor.predict(spec.team_a_id, spec.team_b_id, spec.best_of,
    fixture_pool, as_of_iso, top_n=top_n, event_name=spec.event,
    series_stage=spec.series_stage)`` exactly once, where
    ``fixture_pool`` is :func:`fixture_map_pool`'s scheduled-date era
    pool (task 134 D2) resolved inside the ``try`` so an uncovered
    fixture date raises :class:`utils.config.ConfigError` and is
    counted as a failure; no ``bootstrap_models`` is passed (D10);
    P17b passes each fixture's ``event`` so a genuinely future fixture
    resolves its ``event_stage`` and veto opponent through the
    pending-placeholder path; M47.1d passes the optional
    ``series_stage`` so a Bo5 Grand Final uses the A A A B A B actor
    order. After the loop one INFO line logs the count of fixtures per
    era name (``"fixture map-pool eras: {'<era>': <n>}"``). With
    ``pre_debut_overrides`` (M55a), each fixture's applied page→override
    key mapping is inverted for its two sides and the predictor
    result's veto actions have those keys mapped back to the side page
    ids (:func:`_remap_result_veto_teams`) before :func:`build_fixture`,
    so every wire veto action carries a stable fixture page id. It
    assembles the fixture via
    :func:`build_fixture`, and ORs the fixture's overall ``per_map``
    intervals into the running ``intervals_present`` bool (D12). One
    ``try/except PER_FIXTURE_ERRORS`` wraps each iteration, logging at
    ERROR with the match id and the exception, incrementing the failure
    count and continuing (D13); ``TypeError``/``AttributeError`` and
    everything else propagate.

    **Timing (P6, log-only).** Inside the ``try``, the
    ``predictor.predict(...)`` call and the :func:`build_fixture` call
    are each timed separately with :func:`time.perf_counter`; after a
    successful append one INFO line is logged per fixture
    (``"fixture %s predicted in %.2fs, assembled in %.2fs"``) and both
    totals accumulate into local floats. At the end one aggregate INFO
    line reports the totals over *successful* fixtures
    (``"predicted %d fixture(s) in %.1fs total (mean %.1fs/fixture),
    assembled in %.1fs total"``), guarding the mean against a zero
    count. A failed fixture logs nothing extra — its existing ERROR
    line already names it (a partial duration for a failed prediction
    is noise). The return tuple and signature are otherwise unchanged;
    the totals are exposed only through the optional ``timings``
    out-dict (populated when not ``None``) so ``main()`` can put
    ``predict_seconds`` on the summary line.

    Args:
        predictor: The single :class:`drivers.predict.Predictor`
            instance built by ``main()``.
        specs: The kept :class:`FixtureSpec` list (already past-dropped
            and invalid-free, from :func:`read_fixtures`).
        team_names: The ``team_id → display name`` mapping.
        as_of_iso: The shared as-of ISO string for every ``predict``
            call (D8; keyword-only).
        top_n: The ``--top-n`` knob forwarded to every ``predict`` call
            (keyword-only).
        timings: An optional mutable out-dict (keyword-only) that, when
            not ``None``, is populated with ``predict_seconds`` and
            ``assemble_seconds`` — the accumulated wall seconds over
            successful fixtures — so ``main()`` can read them without a
            return-type change. ``None`` (the default) means the totals
            are only logged, not returned.
        thresholds: The validated
            :class:`presentation.narrative.NarrativeThresholds`
            forwarded to :func:`build_fixture`; ``None`` (the default)
            lets :func:`build_fixture` load them itself.
        unknown_team_policy: ``"cold_start"`` (the default; task 124
            D2) forecasts unknown-team fixtures using their scraped
            side names, while ``"exclude"`` (D3) drops them as
            non-failures (keyword-only).
        counts: An optional mutable out-dict (keyword-only) that, when
            not ``None``, is populated with ``cold_start`` and
            ``excluded_unknown_team`` fixture counts (task 124 D5).
        era_config: The loaded :class:`utils.config.Config` used to
            resolve each fixture's scheduled-date era pool (task 134
            D2). ``None`` (the default) loads ``config.json`` once via
            :func:`utils.config.load_config` before the loop; that
            load's :class:`utils.config.ConfigError` propagates and is
            fatal before any fixture.
        pre_debut_overrides: Optional M55a ``page_id -> override key``
            mapping of entries that apply to this export
            (keyword-only). For each fixture, keys belonging to its
            two sides are mapped back to the side page id in every
            veto action before reshaping, so wire veto actions carry
            stable fixture page ids. ``None`` (the default) leaves
            actions untouched.

    Returns:
        A ``(fixtures, failures, intervals_present)`` tuple: the
        successfully assembled :class:`presentation.contract.Fixture`
        list (in spec order), the count of per-fixture failures caught
        and excluded, and the D12 OR-ed ``intervals_present`` bool
        (``False`` when nothing was exported).

    Raises:
        ValueError: If ``unknown_team_policy`` is not one of
            :data:`UNKNOWN_TEAM_POLICIES` (raised before the loop).
        ConfigError: If ``era_config`` is ``None`` and loading the
            default ``config.json`` fails, or if a fixture's scheduled
            date has no covering era (the per-fixture case is caught
            by :data:`PER_FIXTURE_ERRORS` and counted as a failure).
        TypeError / AttributeError / anything outside
            :data:`PER_FIXTURE_ERRORS`: Propagated unchanged from
            ``predictor.predict`` or :func:`build_fixture` (D13's
            "never caught" policy).
    """
    if unknown_team_policy not in UNKNOWN_TEAM_POLICIES:
        raise ValueError(
            f"unknown_team_policy {unknown_team_policy!r} is not one "
            f"of {list(UNKNOWN_TEAM_POLICIES)}"
        )
    if era_config is None:
        era_config = load_config()
    fixtures: list[contract.Fixture] = []
    failures = 0
    cold_start = 0
    excluded_unknown_team = 0
    intervals_present = False
    predict_seconds = 0.0
    assemble_seconds = 0.0
    era_counts: dict[str, int] = {}
    for spec in specs:
        try:
            missing = [
                team_id
                for team_id in (spec.team_a_id, spec.team_b_id)
                if team_id not in team_names
            ]
            if missing and unknown_team_policy == "exclude":
                logger.info(
                    "fixture %s excluded: unknown_team %s",
                    spec.match_id,
                    missing,
                )
                excluded_unknown_team += 1
                continue
            fixture_names: Mapping[str, str] = team_names
            cold_start_pairs = []
            if missing:
                for team_id, scraped_name in (
                    (spec.team_a_id, spec.team_a_name),
                    (spec.team_b_id, spec.team_b_name),
                ):
                    if team_id not in missing:
                        continue
                    if scraped_name is None:
                        raise reshape.UnknownTeamError(
                            f"team_id(s) {missing} have no display name "
                            "in the matches table"
                        )
                    cold_start_pairs.append((team_id, scraped_name))
                cold_start_names = dict(cold_start_pairs)
                fixture_names = {**team_names, **cold_start_names}
                logger.info(
                    "fixture %s: team_id(s) %s have no match history; "
                    "forecasting cold-start with scraped name(s) %s",
                    spec.match_id,
                    missing,
                    cold_start_names,
                )
            fixture_pool = fixture_map_pool(spec, era_config)
            era_name = era_config.era_as_of(
                datetime.fromisoformat(spec.scheduled_at)
            ).name
            era_counts[era_name] = era_counts.get(era_name, 0) + 1
            predict_started = time.perf_counter()
            result = predictor.predict(
                spec.team_a_id,
                spec.team_b_id,
                spec.best_of,
                fixture_pool,
                as_of_iso,
                top_n=top_n,
                event_name=spec.event,
                series_stage=spec.series_stage,
            )
            predict_elapsed = time.perf_counter() - predict_started
            key_to_page: dict[str, str] = {}
            if pre_debut_overrides:
                for team_id in (spec.team_a_id, spec.team_b_id):
                    override_key = pre_debut_overrides.get(str(team_id))
                    if override_key is not None:
                        key_to_page[override_key] = team_id
            if key_to_page:
                result = _remap_result_veto_teams(result, key_to_page)
            assemble_started = time.perf_counter()
            fixture = build_fixture(
                result, spec, fixture_names, thresholds=thresholds
            )
            assemble_elapsed = time.perf_counter() - assemble_started
            predict_seconds += predict_elapsed
            assemble_seconds += assemble_elapsed
            if derived.intervals_present(result.per_map):
                intervals_present = True
            fixtures.append(fixture)
            if missing:
                cold_start += 1
            logger.info(
                "fixture %s predicted in %.2fs, assembled in %.2fs",
                spec.match_id,
                predict_elapsed,
                assemble_elapsed,
            )
        except PER_FIXTURE_ERRORS as exc:
            failures += 1
            logger.error("excluding fixture %s: %s", spec.match_id, exc)
    logger.info(
        "fixture map-pool eras: %s",
        dict(sorted(era_counts.items())),
    )
    if fixtures:
        logger.info(
            "predicted %d fixture(s) in %.1fs total (mean %.1fs/fixture), "
            "assembled in %.1fs total",
            len(fixtures),
            predict_seconds,
            predict_seconds / len(fixtures),
            assemble_seconds,
        )
    else:
        logger.info(
            "predicted 0 fixture(s) in %.1fs total, "
            "assembled in %.1fs total",
            predict_seconds,
            assemble_seconds,
        )
    if timings is not None:
        timings["predict_seconds"] = predict_seconds
        timings["assemble_seconds"] = assemble_seconds
    if counts is not None:
        counts["cold_start"] = cold_start
        counts["excluded_unknown_team"] = excluded_unknown_team
    return fixtures, failures, intervals_present


def make_team_history(
    output_dir: Path,
    dataset_version: str,
    *,
    pre_debut_entries: (
        Mapping[str, identity_keys.PreDebutEntry] | None
    ) = None,
) -> levels.TeamHistory | None:
    """Build the fail-soft data-backing history lookup for an export.

    Loads the dataset's raw matches, maps and identities tables plus the
    identity-re-keyed matches table (the same tables the predictor
    reads), builds the page-key lookup, and returns a memoised
    ``(team_id, cutoff) -> (matches, maps)`` closure that maps each
    queried page id through
    :func:`drivers.identity_keys.feature_key_for_page` (with the D6
    filtered M55a pre-debut overrides when given) and then counts
    the team's completed matches and finished maps strictly before the
    cutoff with :func:`utils.asof.matches_as_of` and
    :func:`utils.asof.maps_as_of`.

    When ``team_identities.parquet`` is missing the lookup falls back to
    raw page ids (the raw matches table is used unchanged, with an
    identity mapping) and logs one INFO line, so test datasets without
    identities still work. Any other failure loading the matches or maps
    tables (``FileNotFoundError``, ``OSError``, ``KeyError``,
    ``ValueError``) logs a WARNING and returns ``None``: data backing is
    display-only and never aborts an export.

    Args:
        output_dir: The parent directory the dataset-version subdirectory
            lives under (e.g. ``Path("data")``).
        dataset_version: The dataset version subdirectory name (e.g.
            ``"world"``).
        pre_debut_entries: Optional M55a pre-debut identity artifact
            entries keyed by page id (keyword-only). ``None`` (the
            default) keeps the pre-M55a page-id mapping; a mapping is
            filtered through
            :func:`drivers.identity_keys.applicable_pre_debut_keys`
            against this dataset's lookup and feature keys and passed
            as ``pre_debut=`` to every page-key mapping.

    Returns:
        A memoised :data:`presentation.levels.TeamHistory` closure, or
        ``None`` when the tables cannot be loaded (the caller then
        ships ``data_backing: null`` on every record).

    Raises:
        Nothing: All table-loading failures are caught and turned into
            ``None`` plus a WARNING; the returned closure itself may
            raise ``KeyError`` / ``ValueError`` / ``OSError`` on
            malformed tables, which
            :func:`presentation.levels.apply_display_levels` handles
            fail-soft per record.
    """
    output_dir = Path(output_dir)
    try:
        raw_matches = evaluate.load_matches_table(
            output_dir, dataset_version
        )
        maps_df = evaluate.load_maps_table(output_dir, dataset_version)
    except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
        logger.warning(
            "data backing disabled: could not load dataset tables for "
            "%s/%s (%s)",
            output_dir,
            dataset_version,
            exc,
        )
        return None
    try:
        identities_df = evaluate.load_identities_table(
            output_dir, dataset_version
        )
    except FileNotFoundError:
        logger.info(
            "team_identities.parquet missing for %s/%s; data backing "
            "falls back to raw page ids",
            output_dir,
            dataset_version,
        )
        matches_df = raw_matches
        lookup = None
        pre_debut_keys = None
    except (OSError, KeyError, ValueError) as exc:
        logger.warning(
            "data backing disabled: could not load identities for "
            "%s/%s (%s)",
            output_dir,
            dataset_version,
            exc,
        )
        return None
    else:
        try:
            matches_df = evaluate.load_feature_matches_table(
                output_dir, dataset_version
            )
            lookup = identity_keys.build_page_key_lookup(
                raw_matches, identities_df
            )
            if pre_debut_entries is None:
                pre_debut_keys = None
            else:
                known_keys = set(
                    identity_keys.identity_feature_keys(
                        identities_df
                    ).values()
                )
                pre_debut_keys = identity_keys.applicable_pre_debut_keys(
                    pre_debut_entries, lookup, known_keys
                )
        except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
            logger.warning(
                "data backing disabled: could not build the identity "
                "lookup for %s/%s (%s)",
                output_dir,
                dataset_version,
                exc,
            )
            return None

    @cache
    def history(team_id: str, cutoff: str) -> tuple[int, int]:
        """Count a team's completions strictly before a cutoff.

        Args:
            team_id: The queried vlr.gg page id (or identity key in
                the raw-id fallback path).
            cutoff: The ISO-8601 as-of cutoff string.

        Returns:
            A ``(matches, maps)`` pair of non-negative counts.

        Raises:
            ValueError: If ``cutoff`` is unparseable (propagated from
                :func:`utils.asof.matches_as_of`).
            KeyError: If a table lacks a required column (propagated
                from :func:`utils.asof.matches_as_of` /
                :mod:`utils.asof` map counting).
            OSError: Propagated from date parsing internals if any.
        """
        if lookup is None:
            key = str(team_id)
        else:
            key = identity_keys.feature_key_for_page(
                str(team_id), cutoff, lookup,
                pre_debut=pre_debut_keys,
            )
        matches_count = len(
            asof.matches_as_of(key, cutoff, matches_df)
        )
        maps_count = len(
            asof.maps_as_of(key, cutoff, matches_df, maps_df)
        )
        return matches_count, maps_count

    return history


def build_artifact(
    fixtures: Sequence[contract.Fixture],
    *,
    generated_at: str,
    model_version: str,
    dataset_version: str,
    knobs: dict,
    intervals_present: bool,
    metrics: Mapping[str, object] | None = None,
    results: Sequence[contract.CompletedFixture] | None = None,
    event_catalog: events.EventCatalog | None = None,
    event_stats: dict | None = None,
    team_history: levels.TeamHistory | None = None,
    level_stats: dict | None = None,
) -> contract.Artifact:
    """Assemble the top-level twelve-key artifact dict.

    Fills exactly the twelve required
    :class:`presentation.contract.Artifact` keys
    (``additionalProperties: false`` on the schema means nothing else
    may be present): ``contract_version`` (:data:`contract.CONTRACT_VERSION`),
    the assembled ``fixtures`` and ``results`` (annotated by one
    :func:`presentation.events.apply_event_index` pass and then one
    :func:`presentation.levels.apply_display_levels` pass), the shared
    ``generated_at``/``model_version``/``dataset_version``, the
    ``knobs`` block, the D12 ``intervals_present`` bool, ``metrics``
    — the P21a summary block (``{}`` when ``metrics`` is ``None``, the
    soft-missing default) — the v6 ``events`` list and ``home`` window
    derived in the events pass, and the v7 ``display_levels`` block.

    Args:
        fixtures: The assembled per-fixture wire records.
        generated_at: The shared ISO-8601 export/as-of timestamp
            (keyword-only; equals the ``as_of_date`` of every predict
            call, D8/§6).
        model_version: The decision-I model version string (keyword-only).
        dataset_version: The ``--version`` dataset version string
            (keyword-only).
        knobs: The four-key ``Knobs`` dict (keyword-only; D11).
        intervals_present: The D12 artifact-level boolean (keyword-only).
        metrics: The P21a metrics summary mapping to embed verbatim
            (keyword-only); ``None`` means ``{}`` (the soft-missing
            default, so existing callers keep working).
        results: The completed-match wire records (keyword-only);
            ``None`` means ``[]`` (the pre-P33 default, so existing
            callers keep working).
        event_catalog: The event catalog used to resolve event names
            (keyword-only); ``None`` means an empty catalog (all events
            get ``n-`` fallback keys).
        event_stats: An optional dict populated in place with the
            :func:`presentation.events.apply_event_index` stats
            mapping (keyword-only); ``None`` discards them.
        team_history: The data-backing history lookup
            (keyword-only); ``None`` ships ``data_backing: null`` on
            every record.
        level_stats: An optional dict populated in place with the
            :func:`presentation.levels.apply_display_levels` stats
            (keyword-only); ``None`` discards them.

    Returns:
        The assembled :class:`presentation.contract.Artifact` dict with
        exactly the twelve required keys.

    Raises:
        ValueError: If ``generated_at`` is unparseable or
            timezone-aware (propagated from
            :func:`presentation.events.apply_event_index`), or if a
            record's ``mean_band_width`` is malformed (propagated from
            :func:`presentation.levels.apply_display_levels`).
        KeyError: If a fixture or forecast lacks the display-level
            input structure (propagated from
            :func:`presentation.levels.apply_display_levels`).
        OSError: Propagated from ``team_history`` lookups only when a
            caller's history lets it escape (the standard lookup is
            fail-soft).
    """
    raw_results = [] if results is None else list(results)
    new_fixtures, new_results, event_list, home, stats = (
        events.apply_event_index(
            list(fixtures),
            raw_results,
            generated_at=generated_at,
            catalog=event_catalog,
        )
    )
    if event_stats is not None:
        event_stats.update(stats)
    new_fixtures, new_results, lvl_stats = levels.apply_display_levels(
        new_fixtures,
        new_results,
        generated_at=generated_at,
        team_history=team_history,
    )
    if level_stats is not None:
        level_stats.update(lvl_stats)
    return {
        "contract_version": contract.CONTRACT_VERSION,
        "generated_at": generated_at,
        "model_version": model_version,
        "dataset_version": dataset_version,
        "knobs": knobs,
        "intervals_present": intervals_present,
        "fixtures": new_fixtures,
        "results": new_results,
        "metrics": {} if metrics is None else metrics,
        "events": event_list,
        "home": home,
        "display_levels": levels.display_levels(),
    }


def write_artifact(artifact: dict, path) -> None:
    """Validate and atomically write the artifact (D15).

    Implements §5.3/§14's atomic-write invariant exactly, in order:
    validate the artifact against P1's schema **before** any byte
    touches disk (an invalid artifact never reaches disk at all); create
    the target directory; write the repo's
    ``json.dumps(artifact, indent=2, sort_keys=True) + "\n"``
    serialization to a temp file created **in the same directory**
    (``tempfile.mkstemp(dir=path.parent, prefix=path.name + ".",
    suffix=".tmp")``, so the rename cannot cross a filesystem), flushed
    and fsynced; then ``os.replace`` the temp file onto the target. The
    temp file is removed in a ``finally`` if anything between its
    creation and the replace raises, so a failed run leaves neither a
    half-written artifact nor a stray temp file — and, because the
    rename is atomic and the temp file never overwrites the target
    in place, **on any raise the pre-existing artifact is untouched**.

    Args:
        artifact: The assembled, JSON-native artifact dict to write.
        path: The destination file path (e.g.
            ``data/v1/predictions.json``); its parent directory is
            created if missing.

    Returns:
        None.

    Raises:
        jsonschema.exceptions.ValidationError: If ``artifact`` fails
            :func:`presentation.contract.validate_artifact` (raised
            before any temp file is created).
        OSError: If the directory cannot be created, the temp file
            cannot be created/written, or the ``os.replace`` fails
            (e.g. permissions/disk errors).
        TypeError: If ``artifact`` is not JSON-serializable (propagated
            from ``json.dumps``).
    """
    contract.validate_artifact(artifact)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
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


def load_pre_debut_entries_soft(
    path: Path,
) -> dict[str, identity_keys.PreDebutEntry] | None:
    """Load a pre-debut identity artifact fail-soft (M55a D11).

    A missing file logs INFO and returns ``None``; a malformed file
    (``ValueError`` / ``KeyError`` / ``OSError`` / JSON errors) logs a
    WARNING and returns ``None``. It is never fatal: the export then
    runs without overrides exactly as before M55a.

    Args:
        path: The pre-debut identities artifact path.

    Returns:
        The loaded entry mapping, or ``None`` when the file is missing
        or malformed.

    Raises:
        Nothing; all expected load failures are caught and logged.
    """
    try:
        return identity_keys.load_pre_debut_entries(path)
    except FileNotFoundError:
        logger.info(
            "pre-debut identities artifact %s not found; running "
            "without overrides",
            path,
        )
        return None
    except (OSError, ValueError, KeyError) as exc:
        logger.warning(
            "pre-debut identities artifact %s is malformed (%s); "
            "running without overrides",
            path,
            exc,
        )
        return None


def load_cold_start_priors_soft(
    path: Path,
    *,
    version: str,
    dataset_max_date: str | None,
    is_model_form: bool,
) -> dict[str, float] | None:
    """Load a cold-start priors artifact fail-soft (M55c2 D7).

    Failure policy (a prior problem never fails an export):

    - missing file -> INFO, ``None`` (flat);
    - malformed (``ValueError`` / ``KeyError`` / ``TypeError`` / JSON
      or OS errors) -> WARNING, ``None``;
    - a non-model-form version -> WARNING, ``None``;
    - a stale artifact (``dataset_version`` differs from ``version``
      or ``dataset_max_date`` differs from the current feature
      table's max date) -> WARNING, ``None``;
    - no entries -> INFO, ``None``.

    Args:
        path: The cold-start priors artifact path.
        version: The export ``--version`` dataset subdirectory.
        dataset_max_date: The current feature table's max parsed date
            as an ISO string (or ``None`` when unavailable).
        is_model_form: Whether the export version carries
            ``model_form.json``.

    Returns:
        The validated ``key -> prior`` mapping, or ``None`` to run
        flat.

    Raises:
        Nothing; all expected load failures are caught and logged.
    """
    try:
        loaded = cold_start_priors_driver.load_cold_start_priors(path)
    except FileNotFoundError:
        logger.info(
            "cold-start priors artifact %s not found; running flat",
            path,
        )
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(
            "cold-start priors artifact %s is malformed (%s); "
            "running flat",
            path,
            exc,
        )
        return None
    if not is_model_form:
        logger.warning(
            "cold-start priors artifact %s given for a non-model-form "
            "version %s; running flat",
            path,
            version,
        )
        return None
    if (
        loaded.dataset_version != version
        or loaded.dataset_max_date != dataset_max_date
    ):
        logger.warning(
            "cold-start priors artifact %s is stale (dataset_version=%r "
            "dataset_max_date=%r vs current %r/%r); running flat",
            path,
            loaded.dataset_version,
            loaded.dataset_max_date,
            version,
            dataset_max_date,
        )
        return None
    if not loaded.entries:
        logger.info(
            "cold-start priors artifact %s has no entries; running flat",
            path,
        )
        return None
    return loaded.mapping


def _feature_max_date_soft(
    matches_df, *, version: str
) -> str | None:
    """Return the current feature table's max date, fail-soft.

    Args:
        matches_df: The raw matches table already loaded by the export
            (re-keying preserves its dates, so its max equals the
            feature table's max).
        version: The export version label used in the warning.

    Returns:
        The maximum parsed date as an ISO string, or ``None`` when the
        table is empty or cannot be parsed.

    Raises:
        Nothing; parse failures log a WARNING and return ``None``.
    """
    try:
        if len(matches_df) == 0:
            return None
        parsed = asof.parse_date_column(matches_df["date"])
        return parsed.max().isoformat()
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "could not compute the current dataset max date for %s "
            "(%s); cold-start priors will be treated as stale",
            version,
            exc,
        )
        return None


def predictor_inputs(
    output_dir, version: str
) -> tuple[
    dict[str, identity_keys.PreDebutEntry] | None,
    dict[str, float] | None,
]:
    """Load the default Predictor inputs fail-soft for one version.

    M45 additive helper for the era_d00 shadow driver. It reproduces
    ``main``'s default-path calls exactly: the pre-debut identities
    artifact at ``<output_dir>/<version>/pre_debut_identities.json``
    via :func:`load_pre_debut_entries_soft`, and the cold-start priors
    artifact at
    ``<output_dir>/<version>/cold_start_priors.json`` via
    :func:`load_cold_start_priors_soft` with ``version``, the current
    feature tables' max date from :func:`_feature_max_date_soft` over
    :func:`drivers.evaluate.load_matches_table`, and
    ``is_model_form`` = whether ``<output_dir>/<version>/model_form.json``
    exists. ``main`` itself is not refactored.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")`` or ``"data"``).
        version: The dataset version subdirectory name (e.g.
            ``"world"``).

    Returns:
        A ``(pre_debut_entries, cold_start_priors_map)`` pair; either
        element is ``None`` when its artifact is absent, malformed,
        stale or otherwise unusable under the soft loaders' rules.

    Raises:
        FileNotFoundError: If ``matches.parquet`` is missing for the
            version (propagated from
            :func:`drivers.evaluate.load_matches_table`).
        OSError: On another matches-table read failure (propagated).
        KeyError: If the matches table lacks a required column
            (propagated from :func:`_feature_max_date_soft` or the
            soft loaders).
    """
    output_dir = Path(output_dir)
    pre_debut_path = (
        output_dir / version / PRE_DEBUT_IDENTITIES_FILENAME
    )
    cold_start_path = (
        output_dir / version / COLD_START_PRIORS_FILENAME
    )
    pre_debut_entries = load_pre_debut_entries_soft(pre_debut_path)
    matches_df = evaluate.load_matches_table(output_dir, version)
    is_model_form = (
        output_dir / version / "model_form.json"
    ).exists()
    dataset_max_date = _feature_max_date_soft(
        matches_df, version=version
    )
    cold_start_priors_map = load_cold_start_priors_soft(
        cold_start_path,
        version=version,
        dataset_max_date=dataset_max_date,
        is_model_form=is_model_form,
    )
    return pre_debut_entries, cold_start_priors_map


def _load_pre_debut_retained(path: Path) -> dict[str, int | None]:
    """Read each artifact entry's ``retained`` count fail-soft.

    Used only for the per-override INFO log line; a read/parse failure
    returns an empty mapping rather than affecting the export.

    Args:
        path: The already-validated pre-debut identities artifact path.

    Returns:
        A ``page_id -> retained`` mapping (empty on any read/parse
        failure).

    Raises:
        Nothing.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = raw.get("entries", [])
        out: dict[str, int | None] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            page_id = entry.get("page_id")
            retained = entry.get("retained")
            if isinstance(page_id, str):
                out[page_id] = (
                    retained if isinstance(retained, int) else None
                )
        return out
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _applicable_pre_debut_entries(
    entries: Mapping[str, identity_keys.PreDebutEntry] | None,
    matches_df,
    output_dir: Path,
    version: str,
) -> dict[str, identity_keys.PreDebutEntry]:
    """Apply the D6 filter to entries for export-side logging/counting.

    Loads the identities table fail-soft (a failure logs a WARNING and
    returns an empty mapping) and filters ``entries`` through
    :func:`drivers.identity_keys.applicable_pre_debut_keys` against
    this export's page-key lookup and feature keys.

    Args:
        entries: The loaded pre-debut entries, or ``None``.
        matches_df: The raw matches table already loaded by the export.
        output_dir: The export ``--output-dir``.
        version: The export ``--version`` dataset subdirectory.

    Returns:
        A ``page_id -> PreDebutEntry`` mapping of the entries that
        apply to this export (empty when ``entries`` is falsy or the
        identities table cannot be loaded).

    Raises:
        Nothing; identities-table failures are logged and treated as no
        overrides.
    """
    if not entries:
        return {}
    try:
        identities_df = evaluate.load_identities_table(
            output_dir, version
        )
    except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
        logger.warning(
            "pre-debut overrides disabled for this export: could not "
            "load identities (%s)",
            exc,
        )
        return {}
    try:
        lookup = identity_keys.build_page_key_lookup(
            matches_df, identities_df
        )
        known_keys = set(
            identity_keys.identity_feature_keys(identities_df).values()
        )
    except (KeyError, ValueError) as exc:
        logger.warning(
            "pre-debut overrides disabled for this export: could not "
            "build the identity lookup (%s)",
            exc,
        )
        return {}
    applicable = identity_keys.applicable_pre_debut_keys(
        entries, lookup, known_keys
    )
    return {
        page: entries[page]
        for page in applicable
        if page in entries
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the export_predictions.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]`` (argparse's standard behavior). Passed
            through explicitly so tests can exercise the flags without
            touching the process-wide ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with sixteen attributes, in
        declaration order: ``version`` (``str``, default ``"v1"``),
        ``output_dir`` (``str``, default ``"data"``),
        ``site_version`` (``str | None``;
        the ``--site-version`` output/log/archive directory, where
        ``None`` means ``version``), ``fixtures`` (``str | None``,
        default ``None``; ``None`` means the D25 default — the scraped
        ``<output-dir>/<version>/upcoming_fixtures.json`` written by
        ``drivers.scrape_fixtures``), ``as_of_date`` (``str`` or
        ``None``; ``None`` means D8's run time — assumption A5),
        ``n_samples`` (``int``, default
        :data:`drivers.predict.DEFAULT_N_SAMPLES`), ``seed`` (``int``,
        default :data:`drivers.predict.DEFAULT_SEED`), ``ci_level``
        (``float``, default :data:`drivers.predict.DEFAULT_CI_LEVEL`),
        ``top_n`` (``int``, default
        :data:`drivers.predict.DEFAULT_TOP_N`) and
        ``max_failure_fraction`` (``float``, default
        :data:`DEFAULT_MAX_FAILURE_FRACTION`) and
        ``unknown_team_policy`` (``str``, one of
        :data:`UNKNOWN_TEAM_POLICIES`, default ``"cold_start"``; task
        124 D3), ``branding_overrides`` (``str``, default
        :data:`DEFAULT_BRANDING_OVERRIDES`) and ``logo_root``
        (``str``, default :data:`DEFAULT_LOGO_ROOT`; D38/P39b),
        ``pre_debut_identities`` (``str | None``, default ``None``,
        meaning ``<output-dir>/<version>/pre_debut_identities.json``;
        M55a D11), ``tracked_events`` (``str``) and
        ``cold_start_priors`` (``str | None``, default ``None``,
        meaning ``<output-dir>/<version>/cold_start_priors.json``;
        M55c2 D7). The
        four knob flags'
        values land in the artifact's ``knobs`` block (D11), and their
        defaults are read from ``drivers.predict``'s constants — never
        re-typed as literals — so they cannot drift.

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior,
            e.g. an unknown flag or a non-float ``--max-failure-fraction``).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build the presentation artifact from the scraped "
            "upcoming_fixtures.json (or an explicit --fixtures path): "
            "read the fixture list, build one Predictor, "
            "predict/derive/reshape/assemble one fixture at a time, "
            "validate the result against the wire contract, and write "
            "predictions.json atomically to <output-dir>/<version>/."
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
        help=(
            "parent directory the version subdirectory lives under "
            "(default: data)"
        ),
    )
    parser.add_argument(
        "--site-version",
        default=None,
        help=(
            "site directory for predictions.json, forecast_log.jsonl "
            "and results_archive.json; defaults to --version (D36)"
        ),
    )
    parser.add_argument(
        "--fixtures",
        default=None,
        help=(
            "explicit path override for the fixture list (default: "
            "<output-dir>/<version>/upcoming_fixtures.json, written by "
            "drivers.scrape_fixtures); each fixture's 'event' string "
            "is passed through as event_name so a genuinely future "
            "fixture predicts end to end (P17b) — the event must "
            "contain a parseable 'Stage N' token"
        ),
    )
    parser.add_argument(
        "--as-of-date",
        default=None,
        help=(
            "as-of cutoff for every predict call, the artifact's "
            "generated_at and decision H's past-drop reference "
            "(ISO-8601, naive UTC; default: the run time)"
        ),
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=predict.DEFAULT_N_SAMPLES,
        help=(
            "M29 veto sequences sampled per predict call by the M31 "
            "pipeline; lands in the artifact's knobs.n_samples "
            f"(default: {predict.DEFAULT_N_SAMPLES})"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=predict.DEFAULT_SEED,
        help=(
            "seed for the per-call numpy.default_rng; lands in the "
            f"artifact's knobs.seed (default: {predict.DEFAULT_SEED})"
        ),
    )
    parser.add_argument(
        "--ci-level",
        type=float,
        default=predict.DEFAULT_CI_LEVEL,
        help=(
            "interval/spread level in (0, 1); lands in the artifact's "
            f"knobs.ci_level (default: {predict.DEFAULT_CI_LEVEL})"
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=predict.DEFAULT_TOP_N,
        help=(
            "how many highest-probability enumerated veto sequences to "
            "rank into each fixture's top_vetos listing; lands in the "
            f"artifact's knobs.top_n (default: {predict.DEFAULT_TOP_N})"
        ),
    )
    parser.add_argument(
        "--max-failure-fraction",
        type=float,
        default=DEFAULT_MAX_FAILURE_FRACTION,
        help=(
            "abort (writing nothing) when failed/attempted exceeds this "
            f"fraction, strictly (default: {DEFAULT_MAX_FAILURE_FRACTION} "
            "— tolerates exactly half); must be in [0, 1]"
        ),
    )
    parser.add_argument(
        "--unknown-team-policy",
        choices=UNKNOWN_TEAM_POLICIES,
        default="cold_start",
        help=(
            "what to do with a fixture whose team id has no match "
            "history: 'cold_start' forecasts it with the scraped side "
            "name, 'exclude' drops it as a non-failure "
            "(default: cold_start; task 124 D3)"
        ),
    )
    parser.add_argument(
        "--branding-overrides",
        default=str(DEFAULT_BRANDING_OVERRIDES),
        help=(
            "hand-edited team identity overrides file "
            "(default: <repo>/team_branding_overrides.json; P39b)"
        ),
    )
    parser.add_argument(
        "--logo-root",
        default=str(DEFAULT_LOGO_ROOT),
        help=(
            "site public root holding logos/<id>.png; logos resolve "
            "only when the file exists under it "
            "(default: <repo>/web/public; P39b)"
        ),
    )
    parser.add_argument(
        "--pre-debut-identities",
        default=None,
        help=(
            "M55a pre-debut identity artifact path (default: "
            "<output-dir>/<version>/pre_debut_identities.json; "
            "missing/malformed is non-fatal)"
        ),
    )
    parser.add_argument(
        "--tracked-events",
        default=str(DEFAULT_TRACKED_EVENTS),
        help=(
            "event registry JSON read fail-soft for display metadata "
            "(event ids, kind, region, season, status); merged with "
            "the dataset version's config event scope "
            "(default: <repo>/tracked_events.json; P41a)"
        ),
    )
    parser.add_argument(
        "--cold-start-priors",
        default=None,
        help=(
            "M55c2 cold-start priors artifact path (default: "
            "<output-dir>/<version>/cold_start_priors.json; "
            "missing/malformed/stale is non-fatal and runs flat)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the export end to end.

    Logging is configured first. ``--max-failure-fraction`` is
    validated to lie in ``[0, 1]`` and ``--as-of-date`` is resolved and
    validated (naive; unparseable or timezone-aware → ``ValueError``)
    **before any I/O**; the resolved ``as_of``'s
    ``isoformat(timespec="seconds")`` becomes the shared as-of string
    (D8/A5). The fixture path is resolved — the scraped default
    (:func:`default_fixtures_path`) when ``--fixtures`` is ``None``,
    else the explicit override — and the fixtures are read and
    past-dropped (:func:`read_fixtures` — the drop happens before the
    predictor is built, so a fully-past list costs no per-fixture
    work; a missing default file is logged with the
    ``drivers.scrape_fixtures`` hint before its ``FileNotFoundError``
    propagates unchanged). The
    ``matches.parquet`` table is loaded and the name map built (D6),
    the completed results are built (:func:`export_results`) and any
    upcoming spec whose ``match_id`` is already completed is dropped
    (D15). Before the predictor is built, the task 124 D4 all-unknown
    scraper guard raises :class:`ExportAbortedError` when the kept
    specs carry at least :data:`ALL_UNKNOWN_GUARD_MIN_TEAMS` distinct
    team ids and none of them is in ``team_names``. The single
    :class:`drivers.predict.Predictor` is then constructed
    **unconditionally** (D13's fatal path — no ``try`` around it, so
    the D10/temperature guards fire on every run, even an empty one),
    the model version is read softly (D17). The optional
    ``model_form.json`` sidecar is loaded once
    (:func:`drivers.evaluate.load_model_form_artifact`, reused later by
    the D37 null-interval log) and the committed metrics summary is
    read (D5): absent logs a warning and ships ``metrics = {}``; a
    summary whose ``map_model_form`` differs from the live sidecar's
    form name logs a warning naming both and ships ``metrics = {}``
    (D5b — absent, not wrong); on a match the summary is embedded
    verbatim and a ``model_version`` mismatch only warns. The fixture
    loop then runs
    (:func:`export_fixtures` with ``--unknown-team-policy``, timing
    each fixture's ``predict`` and ``build_fixture``; unknown-team
    drops under ``exclude`` are removed from ``attempted``), the P6
    diagnostic pass runs over the
    returned fixtures (:func:`count_null_interval_maps` for the D19
    null-interval tally and :func:`coverage_diagnostic` for the §8
    gap, one INFO line per fixture), the D19 null-interval verdict is
    logged (WARNING naming ``train_bootstrap_replicates.py`` when any
    null intervals are present, else INFO; model-form versions log INFO
    with the D37 text when no replicate file exists, and WARNING naming
    ``train_bootstrap_replicates.py`` when a replicate file exists but
    intervals are null), D14's threshold abort is
    applied, team identities are loaded and applied (D38: the site's
    ``team_branding.json`` plus the overrides file, fail-soft, branding
    both fixtures and results), the event catalog is loaded fail-soft
    (:func:`load_event_catalog` from ``--tracked-events`` plus the
    dataset version's config scope), the artifact is assembled
    (:func:`build_artifact`, which runs the single
    :func:`presentation.events.apply_event_index` pass) and written
    (:func:`write_artifact`), and
    one INFO summary line is logged — extended, per D22 (and M55c2's
    trailing ``cold_start_priors=<n>``), with
    ``null_interval_maps``, ``predict_seconds`` and
    ``elapsed_seconds`` appended after the existing fields, task 124
    D6's ``cold_start`` and ``excluded_unknown_team`` appended at the
    end, and ``branded_teams`` / ``neutral_teams`` / ``colour_clashes``
    appended last (D38), then P41a's ``events=%d events_current=%d
    events_upcoming=%d events_completed=%d events_unresolved=%d
    home_mode=%s home_fixtures=%d`` appended at the end, and task 132's
    ``backing_solid=%d backing_limited=%d backing_no_history=%d
    backing_null=%d veto_low=%d veto_moderate=%d veto_high=%d``
    appended last of all, then M55a's
    ``pre_debut_continue=%d pre_debut_new=%d`` (fixture-side counts)
    appended after the existing fields. The applicable pre-debut
    overrides are also passed to :func:`export_fixtures`, which maps
    each fixture's applied override keys back to its side page ids in
    every veto action before reshaping, so wire ``team`` values stay
    the fixture's stable page ids. The team-history lookup for
    data backing is built fail-soft via :func:`make_team_history`
    after the event catalog.

    **Fixture map pools (task 134 D2).** ``config.json`` is loaded
    once before the fixture loop; :func:`export_fixtures` resolves
    each fixture's veto pool from the era covering its
    ``scheduled_at`` UTC calendar date (not the as-of date) and logs
    one INFO line with the count of fixtures per era name.

    **Timing (P6).** A run-level :func:`time.perf_counter` starts
    immediately after ``logging.basicConfig`` (so the ``elapsed``
    figure covers everything the process does, including flag
    validation), and the single ``Predictor`` construction is timed and
    logged (``"predictor constructed in %.2fs (version=%s)"``). The
    per-fixture ``predict``/``assemble`` seconds come back from
    :func:`export_fixtures` via its ``timings`` out-dict; nothing else
    is timed here.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` always. There is no nonzero exit-code path: the hard
            failures are raises that propagate to the caller.

    Raises:
        ValueError: If ``--max-failure-fraction`` is outside ``[0, 1]``
            or ``--as-of-date`` is unparseable/timezone-aware (both
            before any I/O); or if the ``Predictor`` constructor
            rejects ``n_samples``/``ci_level`` or trips a staleness
            guard (D13's fatal path).
        ConfigError: If ``config.json`` fails validation — propagated
            from :func:`utils.config.load_config`, called once before
            the fixture loop; if the ``narrative`` config section is
            missing or malformed — propagated from
            :func:`presentation.narrative.load_thresholds`, called once
            before the fixture loop; or if the ``results_scope``
            config section is missing or malformed — propagated from
            :func:`presentation.results.load_results_scope` via
            :func:`export_results`.
        ValueError: If the forecast log is malformed — propagated from
            :func:`presentation.forecast_log.read_log` via
            :func:`export_results`.
        ValueError: If the committed ``metrics_summary.json`` is present
            but malformed (invalid JSON or wrong shape) — propagated
            from :func:`presentation.metrics.load_metrics_summary`; a
            corrupt committed summary is a bug, not a soft miss. Also
            if ``model_form.json`` exists but fails validation —
            propagated from
            :func:`drivers.evaluate.load_model_form_artifact`.
        FileNotFoundError: If the fixtures file, ``matches.parquet`` or
            a required fitted artifact does not exist — propagated
            unchanged (a missing *default* fixtures file is first
            logged with an ERROR hint naming
            ``python -m drivers.scrape_fixtures``).
        FixtureFileError: If the fixtures file is unreadable or
            malformed at file level (propagated from
            :func:`read_fixtures`).
        ExportAbortedError: If the task 124 D4 all-unknown scraper
            guard fires before the predictor is built, or if the D14
            failure-fraction threshold is exceeded (nothing is written).
            Team-branding data problems never raise: D38 branding is
            fail-soft (missing/malformed files and bad entries log
            WARNING/INFO and continue with null identities / neutral
            colours).
        TypeError / AttributeError: Propagated unchanged from the
            fixture loop for programming errors (never caught, D13).
        jsonschema.exceptions.ValidationError: If the assembled artifact
            fails validation (propagated from :func:`write_artifact`).
        OSError / TypeError: If the artifact cannot be written
            (propagated from :func:`write_artifact`).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_started = time.perf_counter()

    if not (0.0 <= args.max_failure_fraction <= 1.0):
        raise ValueError(
            f"--max-failure-fraction must be in [0, 1], got "
            f"{args.max_failure_fraction}"
        )

    if args.as_of_date is None:
        # `timezone.utc` (not 3.11+'s UTC) keeps Python 3.10 parity with
        # ci.yml / refresh.yml; ruff's UP017 disagrees, so it is suppressed.
        as_of = datetime.now(timezone.utc).replace(  # noqa: UP017
            tzinfo=None, microsecond=0
        )
    else:
        try:
            as_of = datetime.fromisoformat(args.as_of_date)
        except ValueError as exc:
            raise ValueError(
                f"--as-of-date {args.as_of_date!r} is not a valid "
                f"ISO-8601 datetime: {exc}"
            ) from exc
        if as_of.tzinfo is not None:
            raise ValueError(
                f"--as-of-date {args.as_of_date!r} is timezone-aware; "
                "pass a naive UTC datetime"
            )
        as_of = as_of.replace(microsecond=0)
    as_of_iso = as_of.isoformat(timespec="seconds")

    output_dir = Path(args.output_dir)
    site_version = (
        args.site_version if args.site_version is not None else args.version
    )
    if args.pre_debut_identities is None:
        pre_debut_path = (
            output_dir / args.version / PRE_DEBUT_IDENTITIES_FILENAME
        )
    else:
        pre_debut_path = Path(args.pre_debut_identities)
    if args.cold_start_priors is None:
        cold_start_path = (
            output_dir / args.version / COLD_START_PRIORS_FILENAME
        )
    else:
        cold_start_path = Path(args.cold_start_priors)
    pre_debut_entries = load_pre_debut_entries_soft(pre_debut_path)
    pre_debut_retained = (
        _load_pre_debut_retained(pre_debut_path)
        if pre_debut_entries
        else {}
    )
    if args.fixtures is None:
        fixtures_path = default_fixtures_path(output_dir, args.version)
    else:
        fixtures_path = Path(args.fixtures)

    try:
        specs, stats = read_fixtures(fixtures_path, as_of)
    except FileNotFoundError:
        if args.fixtures is None:
            logger.error(
                "fixtures file %s not found; run 'python -m "
                "drivers.scrape_fixtures --output-dir %s --version %s' "
                "first",
                fixtures_path,
                output_dir,
                args.version,
            )
        raise

    matches_df = evaluate.load_matches_table(output_dir, args.version)
    is_model_form = (
        output_dir / args.version / "model_form.json"
    ).exists()
    dataset_max_date = _feature_max_date_soft(
        matches_df, version=args.version
    )
    cold_start_priors_map = load_cold_start_priors_soft(
        cold_start_path,
        version=args.version,
        dataset_max_date=dataset_max_date,
        is_model_form=is_model_form,
    )
    team_names = reshape.build_team_name_map(matches_df)
    pre_debut_applicable = _applicable_pre_debut_entries(
        pre_debut_entries, matches_df, output_dir, args.version
    )
    pre_debut_overrides: dict[str, str] = {}
    for page, entry in pre_debut_applicable.items():
        if entry.decision in ("continue", "new") and entry.key:
            pre_debut_overrides[page] = entry.key

    result_records, result_counts = export_results(
        matches_df,
        team_names,
        output_dir=output_dir,
        version=args.version,
        site_version=site_version,
    )
    result_ids = {record["match_id"] for record in result_records}
    dropped_upcoming = 0
    if result_ids:
        kept_specs = [
            spec for spec in specs if spec.match_id not in result_ids
        ]
        dropped_upcoming = len(specs) - len(kept_specs)
        specs = kept_specs
        if dropped_upcoming:
            logger.info(
                "dropped %d upcoming fixture(s) already completed",
                dropped_upcoming,
            )

    fixture_team_ids = {spec.team_a_id for spec in specs}
    fixture_team_ids.update(spec.team_b_id for spec in specs)
    if len(fixture_team_ids) >= ALL_UNKNOWN_GUARD_MIN_TEAMS and not any(
        team_id in team_names for team_id in fixture_team_ids
    ):
        raise ExportAbortedError(
            f"none of the {len(fixture_team_ids)} fixture team id(s) "
            "appear in the matches table; likely a scraper team-id parse "
            "bug; writing nothing"
        )

    predictor_started = time.perf_counter()
    predictor_kwargs: dict = {
        "n_samples": args.n_samples,
        "seed": args.seed,
        "ci_level": args.ci_level,
    }
    if pre_debut_entries is not None:
        predictor_kwargs["pre_debut_entries"] = pre_debut_entries
    if cold_start_priors_map is not None:
        predictor_kwargs["cold_start_priors"] = cold_start_priors_map
    try:
        predictor = predict.Predictor(
            output_dir,
            args.version,
            **predictor_kwargs,
        )
    except (ValueError, TypeError) as exc:
        if "cold_start_priors" not in predictor_kwargs:
            raise
        logger.warning(
            "Predictor construction with cold-start priors failed (%s); "
            "reconstructing without priors (flat default)",
            exc,
        )
        retry_kwargs = dict(predictor_kwargs)
        retry_kwargs.pop("cold_start_priors", None)
        predictor = predict.Predictor(
            output_dir,
            args.version,
            **retry_kwargs,
        )
        cold_start_priors_map = None
    logger.info(
        "predictor constructed in %.2fs (version=%s)",
        time.perf_counter() - predictor_started,
        args.version,
    )

    model_version = model_provenance.read_model_version(
        output_dir, args.version
    )
    # Load the optional model-form sidecar once, earlier than the
    # null-interval log below: D5b needs its form name to decide whether
    # the committed metrics summary still describes the live design.
    model_form = evaluate.load_model_form_artifact(output_dir, args.version)
    live_model_form = (
        None if model_form is None else model_form["model_form"]["name"]
    )

    # D5/D5b: read the committed P21a metrics summary, softly. Absent
    # -> {} plus a warning; malformed -> ValueError (a corrupt committed
    # file is a bug). A map_model_form that differs from the live
    # sidecar ships {} (absent, not wrong) plus a warning; otherwise
    # v1 behaviour holds (a model_version mismatch only warns).
    metrics_summary = metrics.load_metrics_summary(
        output_dir / args.version / metrics.SUMMARY_FILENAME
    )
    if metrics_summary is None:
        logger.warning(
            "%s is missing; the artifact's metrics will be {} (run the "
            "evaluation drivers then `python -m drivers.summarize_metrics` "
            "to populate it)",
            output_dir / args.version / metrics.SUMMARY_FILENAME,
        )
        metrics_block: Mapping[str, object] = {}
    elif metrics_summary.get("map_model_form") != live_model_form:
        logger.warning(
            "metrics_summary.json map_model_form %r differs from the "
            "live model form %r; the artifact's metrics will be {}",
            metrics_summary.get("map_model_form"),
            live_model_form,
        )
        metrics_block = {}
    else:
        metrics_block = metrics_summary
        summary_model_version = metrics_summary.get("model_version")
        if (
            summary_model_version != model_version
            and summary_model_version != "unstamped"
            and model_version != "unstamped"
        ):
            logger.warning(
                "metrics_summary.json model_version %r differs from the "
                "artifact's model_version %r; the metrics describe a "
                "different model build",
                summary_model_version,
                model_version,
            )

    # D4: load the P20 narrative thresholds once, before the fixture
    # loop, so a malformed config aborts up front rather than once per
    # fixture.
    thresholds = narrative.load_thresholds()
    # Task 134 D2: load the era config once, before the fixture loop;
    # each fixture's pool is its scheduled-date era's pool.
    era_config = load_config()

    timings: dict[str, float] = {}
    counts: dict[str, int] = {}
    fixtures, failures, intervals_present = export_fixtures(
        predictor,
        specs,
        team_names,
        as_of_iso=as_of_iso,
        top_n=args.top_n,
        timings=timings,
        thresholds=thresholds,
        unknown_team_policy=args.unknown_team_policy,
        counts=counts,
        era_config=era_config,
        pre_debut_overrides=pre_debut_overrides,
    )

    pre_debut_counts = {"continue": 0, "new": 0}
    if pre_debut_applicable:
        for fixture in fixtures:
            for side_key in ("team_a", "team_b"):
                page = str(fixture[side_key]["id"])
                entry = pre_debut_applicable.get(page)
                if entry is None:
                    continue
                if entry.decision not in ("continue", "new"):
                    continue
                logger.info(
                    "fixture %s pre-debut override: page=%s "
                    "decision=%s key=%s retained=%s",
                    fixture["match_id"],
                    page,
                    entry.decision,
                    entry.key,
                    pre_debut_retained.get(page),
                )
                pre_debut_counts[entry.decision] += 1

    if cold_start_priors_map is not None:
        try:
            loaded_priors = (
                cold_start_priors_driver.load_cold_start_priors(
                    cold_start_path
                )
            )
        except (OSError, ValueError, KeyError, TypeError):
            loaded_priors = None
        if loaded_priors is not None:
            cold_entries = {
                str(entry.get("page_id")): entry
                for entry in loaded_priors.entries
                if entry.get("kind") == "fixture_cold"
                and entry.get("page_id") is not None
            }
            used_cold = set()
            for fixture in fixtures:
                for side_key in ("team_a", "team_b"):
                    page = str(fixture[side_key]["id"])
                    entry = cold_entries.get(page)
                    if entry is None or page in used_cold:
                        continue
                    used_cold.add(page)
                    logger.info(
                        "fixture %s cold-start prior: page=%s key=%s "
                        "prior=%.4f",
                        fixture["match_id"],
                        page,
                        entry.get("key"),
                        float(entry.get("prior", 0.0)),
                    )

    null_maps = 0
    total_maps = 0
    for fixture in fixtures:
        per_map = fixture["overall"]["per_map"]
        total_maps += len(per_map)
        null_maps += count_null_interval_maps(per_map)
        diagnostic = coverage_diagnostic(fixture)
        if diagnostic is None:
            logger.info(
                "coverage diagnostic %s: no coverage mass, skipped",
                fixture["match_id"],
            )
        else:
            logger.info(
                "coverage diagnostic %s: mass=%.4f weighted=%.4f "
                "overall=%.4f gap=%+.4f",
                fixture["match_id"],
                diagnostic.mass,
                diagnostic.weighted,
                diagnostic.overall,
                diagnostic.gap,
            )

    replicates_path = (
        output_dir / args.version / evaluate.MODEL_FORM_REPLICATES_FILENAME
    )
    if (
        null_maps > 0
        and model_form is not None
        and not replicates_path.exists()
    ):
        logger.info(
            "%d of %d exported per_map entries carry null intervals; "
            "model-form version: bootstrap intervals are not produced",
            null_maps,
            total_maps,
        )
    elif null_maps > 0 and model_form is not None:
        logger.warning(
            "%d of %d exported per_map entries carry null intervals; "
            "model-form replicate file present but intervals are null "
            "(stale fingerprint or suppressed); run "
            "drivers/train_bootstrap_replicates.py to refresh it",
            null_maps,
            total_maps,
        )
    elif null_maps > 0:
        logger.warning(
            "%d of %d exported per_map entries carry null intervals; run "
            "drivers/train_bootstrap_replicates.py to populate them",
            null_maps,
            total_maps,
        )
    elif total_maps > 0:
        logger.info(
            "all %d exported per_map entries carry intervals", total_maps
        )

    attempted = (
        stats.n_records
        - stats.n_dropped_past
        - dropped_upcoming
        - counts["excluded_unknown_team"]
    )
    failed = stats.n_invalid + failures
    if attempted > 0 and failed / attempted > args.max_failure_fraction:
        raise ExportAbortedError(
            f"{failed} of {attempted} attempted fixture(s) failed "
            f"(fraction {failed / attempted:.3f} > "
            f"--max-failure-fraction {args.max_failure_fraction}); "
            "writing nothing"
        )

    branding_path = output_dir / site_version / BRANDING_FILENAME
    branding_doc = branding.load_branding_doc(branding_path)
    overrides_doc = branding.load_overrides_doc(args.branding_overrides)
    identities = branding.build_identities(
        branding_doc,
        overrides_doc,
        logo_root=Path(args.logo_root),
    )
    fixtures, result_records, identity_stats = branding.apply_identities(
        fixtures, result_records, identities
    )
    event_catalog = load_event_catalog(args.tracked_events, args.version)
    team_history = make_team_history(
        output_dir, args.version,
        pre_debut_entries=pre_debut_entries,
    )

    knobs = {
        "n_samples": args.n_samples,
        "seed": args.seed,
        "ci_level": args.ci_level,
        "top_n": args.top_n,
    }
    event_stats: dict = {}
    level_stats: dict = {}
    artifact = build_artifact(
        fixtures,
        generated_at=as_of_iso,
        model_version=model_version,
        dataset_version=args.version,
        knobs=knobs,
        intervals_present=intervals_present,
        metrics=metrics_block,
        results=result_records,
        event_catalog=event_catalog,
        event_stats=event_stats,
        team_history=team_history,
        level_stats=level_stats,
    )
    artifact_path = output_dir / site_version / ARTIFACT_FILENAME
    write_artifact(artifact, artifact_path)

    logger.info(
        "exported %d fixture(s) to %s (%s/%s): dropped_past=%d "
        "failed=%d intervals_present=%s model_version=%s "
        "dataset_version=%s null_interval_maps=%d/%d "
        "predict_seconds=%.1f elapsed_seconds=%.1f "
        "results=%d results_no_forecast=%d results_failed=%d "
        "cold_start=%d excluded_unknown_team=%d "
        "branded_teams=%d neutral_teams=%d colour_clashes=%d "
        "events=%d events_current=%d events_upcoming=%d "
        "events_completed=%d events_unresolved=%d home_mode=%s "
        "home_fixtures=%d backing_solid=%d backing_limited=%d "
        "backing_no_history=%d backing_null=%d veto_low=%d "
        "veto_moderate=%d veto_high=%d "
        "pre_debut_continue=%d pre_debut_new=%d "
        "cold_start_priors=%d",
        len(fixtures),
        artifact_path,
        output_dir,
        site_version,
        stats.n_dropped_past,
        failed,
        intervals_present,
        model_version,
        args.version,
        null_maps,
        total_maps,
        timings.get("predict_seconds", 0.0),
        time.perf_counter() - run_started,
        result_counts["results"],
        result_counts["results_no_forecast"],
        result_counts["results_failed"],
        counts["cold_start"],
        counts["excluded_unknown_team"],
        identity_stats["branded"],
        identity_stats["neutral"],
        identity_stats["clashes"],
        event_stats["events"],
        event_stats["current"],
        event_stats["upcoming"],
        event_stats["completed"],
        event_stats["unresolved"],
        event_stats["home_mode"],
        event_stats["home_fixtures"],
        level_stats["backing_solid"],
        level_stats["backing_limited"],
        level_stats["backing_no_history"],
        level_stats["backing_null"],
        level_stats["veto_low"],
        level_stats["veto_moderate"],
        level_stats["veto_high"],
        pre_debut_counts["continue"],
        pre_debut_counts["new"],
        len(cold_start_priors_map or {}),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
