"""Tests for the P5 export driver and the decision-I provenance sidecar.

Covers, in plan order: the export CLI's ``parse_args`` defaults and
overrides; fixture reading (D2/D3 validation, D9's past-drop, the
file-level failure modes); ``build_fixture``'s sixteen-key assembly and
the D5 ``bo5_unvalidated`` flag; a full schema round-trip through
``contract.validate_artifact`` and ``json``; an end-to-end ``main()``
run with a stubbed ``Predictor`` and stubbed ``load_matches_table``;
the D12 ``intervals_present`` OR; the D13/D14 failure policy
(per-fixture ``ValueError``/``KeyError``/``ConfigError`` excluded,
``TypeError`` propagated, threshold abort writing nothing, all-past
list writing ``fixtures: []``, constructor failure fatal, bad fraction
rejected before I/O); the D15 atomic write; the decision-I sidecar
reader/writer/CLI; and one ``slow`` + skip-guarded real-v1 smoke test.

**Deliberate choice (item 24).** Every non-``slow`` test stubs both the
``Predictor`` and ``evaluate.load_matches_table``, so no test needs real
artifacts: the per-fixture loop is driven by synthetic
``PredictionResult`` records built with the shared builders in
``tests/_presentation_fixture_builders.py`` (the single copy also
imported by ``tests/test_reshape.py`` and the P7b fixture generator
— extracted here in task 065, plan item 2, replacing the old
per-module copies), and the name map is built from a small synthetic
matches table. Only the final smoke test touches real ``data/v1``, and
it copies the required files into ``tmp_path/v1`` so it never mutates
committed state (A7).
"""

import json
import logging
import shutil
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
import pytest
from jsonschema.exceptions import ValidationError

from drivers import export_predictions as ep
from drivers import identity_keys, model_provenance, predict
from models.greedy_veto_simulator import SimulatedVetoAction
from presentation import (
    contract,
    forecast_log,
    levels,
    metrics,
    narrative,
    results,
    results_archive,
)
from tests._presentation_fixture_builders import (
    _load_matches_table_stub,
    _make_actions,
    _make_per_map,
    _make_ranked_entry,
    _make_result,
    _make_series,
    _make_spec,
    _run_export_main,
    _stub_matches_df,
    _StubPredictor,
    _team_names,
    _write_json,
)
from tests._shared import _real_v1_available as _real_v1_tables_available
from utils.config import load_config

# --------------------------------------------------------------------------
# Local helpers (this file only).
# --------------------------------------------------------------------------


class _RaisingCtor:
    """A ``Predictor`` stand-in whose construction always raises ValueError.

    Used to test that a construction-time failure (the D10/temperature
    staleness guard's shape) propagates out of ``main()`` and writes
    nothing, per D13's "fatal, before any fixture" policy.
    """

    def __init__(self, output_dir, version, *, n_samples, seed, ci_level,
                 bootstrap_models=None):
        """Raise a construction-time ValueError.

        Args:
            output_dir: Ignored.
            version: Ignored.
            n_samples: Ignored.
            seed: Ignored.
            ci_level: Ignored.
            bootstrap_models: Ignored.

        Returns:
            Nothing (always raises).

        Raises:
            ValueError: Always, with a staleness-guard-shaped message.
        """
        raise ValueError("staleness guard tripped (test stub)")


class _NonStageRaisingPredictor(_StubPredictor):
    """A ``_StubPredictor`` that raises for non-Stage events (P17b D6).

    Mirrors the real ``event_stage`` ``ValueError`` for a fixture whose
    ``event`` string carries no parseable ``Stage N`` token, so the D13
    per-fixture exclusion and D14 threshold are exercised against the
    exact failure shape P17b documents.
    """

    def predict(self, team_a, team_b, best_of, map_pool, as_of_date, *,
                top_n, event_name=None, series_stage=None):
        """Raise the event-stage ValueError for non-Stage events.

        Args:
            team_a: The queried team A id (forwarded).
            team_b: The queried team B id (forwarded).
            best_of: The ``"Bo<N>"`` string (forwarded).
            map_pool: The map pool (forwarded).
            as_of_date: The shared as-of ISO string (forwarded).
            top_n: The ``--top-n`` knob (forwarded).
            event_name: The fixture's event string; a non-blank value
                lacking a ``"Stage"`` token raises.
            series_stage: The optional series-stage label (M47.1d).

        Returns:
            The parent's next canned result for Stage-tagged events.

        Raises:
            ValueError: If ``event_name`` is set and lacks ``"Stage"``.
            RuntimeError: Propagated from the parent when no results
                are canned.
        """
        if event_name and "Stage" not in event_name:
            raise ValueError(
                f"event {event_name!r} has no parseable 'Stage N' token"
            )
        return super().predict(
            team_a, team_b, best_of, map_pool, as_of_date, top_n=top_n,
            event_name=event_name, series_stage=series_stage,
        )


def _make_test_artifact():
    """Build a minimal, schema-valid artifact dict from synthetic stubs.

    Returns:
        A complete ``contract.Artifact``-shaped dict with one Bo3
        fixture, stub knobs, ``intervals_present=False`` and empty
        ``metrics``.

    Raises:
        Nothing (the synthetic inputs are well-formed).
    """
    fixture = ep.build_fixture(
        _make_result(), _make_spec("1"), _team_names()
    )
    return ep.build_artifact(
        [fixture],
        generated_at="2026-09-13T10:00:00",
        model_version="abc1234",
        dataset_version="v1",
        knobs={"n_samples": 30, "seed": 5, "ci_level": 0.9, "top_n": 10},
        intervals_present=False,
    )


def _raising_validate_artifact(artifact):
    """A ``validate_artifact`` stand-in that always raises ValidationError.

    Used to exercise D15's "validate before any byte touches disk"
    invariant: when this is monkeypatched over
    ``presentation.contract.validate_artifact``, ``write_artifact``
    must leave a pre-existing artifact byte-identical and create no
    temp file.

    Args:
        artifact: The artifact dict (ignored).

    Returns:
        Nothing (always raises).

    Raises:
        jsonschema.exceptions.ValidationError: Always, with "boom".
    """
    raise ValidationError("boom")


def _raising_replace(src, dst):
    """An ``os.replace`` stand-in that always raises OSError.

    Used to exercise D15's ``finally`` cleanup: when this is
    monkeypatched over ``os.replace``, ``write_artifact`` must remove
    the already-created temp file and leave a pre-existing artifact
    untouched.

    Args:
        src: The source path (ignored).
        dst: The destination path (ignored).

    Returns:
        Nothing (always raises).

    Raises:
        OSError: Always, with "replace failed".
    """
    raise OSError("replace failed")


def _real_v1_smoke_available():
    """Report whether the real v1 tables and the four fitted models exist.

    The Convention-B-style skip guard for the smoke test: the parquet
    half is delegated to ``tests._shared._real_v1_available`` (the
    five bare table names), and this file additionally requires the
    four fitted ``*_model.json`` artifacts the export consumes.

    Returns:
        A bool: ``True`` iff all five ``data/v1/*.parquet`` tables and
        ``ordinal_logit_model.json`` / ``temperature_scaling_model.json``
        / ``conditional_logit_ban_model.json`` /
        ``conditional_logit_pick_model.json`` exist.

    Raises:
        Nothing.
    """
    return _real_v1_tables_available() and all(
        Path(f"data/v1/{name}.json").exists()
        for name in (
            "ordinal_logit_model",
            "temperature_scaling_model",
            "conditional_logit_ban_model",
            "conditional_logit_pick_model",
        )
    )


# --------------------------------------------------------------------------
# parse_args
# --------------------------------------------------------------------------


def test_parse_args_defaults():
    # Defaults come from predict.DEFAULT_* / the module constants —
    # never re-typed literals — including the two P39b branding flags.
    args = ep.parse_args([])
    assert args.version == "v1"
    assert args.output_dir == "data"
    assert args.fixtures is None
    assert args.as_of_date is None
    assert args.n_samples == predict.DEFAULT_N_SAMPLES
    assert args.seed == predict.DEFAULT_SEED
    assert args.ci_level == predict.DEFAULT_CI_LEVEL
    assert args.top_n == predict.DEFAULT_TOP_N
    assert args.max_failure_fraction == ep.DEFAULT_MAX_FAILURE_FRACTION
    assert args.branding_overrides == str(
        ep.REPO_ROOT / "team_branding_overrides.json"
    )
    assert args.logo_root == str(ep.REPO_ROOT / "web" / "public")
    assert args.tracked_events == str(ep.REPO_ROOT / "tracked_events.json")


def test_parse_args_full_override():
    # Every flag overridable in one run.
    args = ep.parse_args(
        [
            "--version", "v2",
            "--output-dir", "/tmp/out",
            "--fixtures", "custom.json",
            "--as-of-date", "2026-09-13T10:00:00",
            "--n-samples", "5",
            "--seed", "99",
            "--ci-level", "0.8",
            "--top-n", "3",
            "--max-failure-fraction", "0.25",
            "--branding-overrides", "/tmp/overrides.json",
            "--logo-root", "/tmp/public",
            "--tracked-events", "/tmp/tracked_events.json",
        ]
    )
    assert args.version == "v2"
    assert args.output_dir == "/tmp/out"
    assert args.fixtures == "custom.json"
    assert args.as_of_date == "2026-09-13T10:00:00"
    assert args.n_samples == 5
    assert args.seed == 99
    assert args.ci_level == pytest.approx(0.8)
    assert args.top_n == 3
    assert args.max_failure_fraction == pytest.approx(0.25)
    assert args.branding_overrides == "/tmp/overrides.json"
    assert args.logo_root == "/tmp/public"
    assert args.tracked_events == "/tmp/tracked_events.json"


# --------------------------------------------------------------------------
# Fixture reading (D2/D3/D9 + file-level failures)
# --------------------------------------------------------------------------


def test_read_fixtures_valid_two_records(tmp_path):
    # A valid two-record file parses to two FixtureSpecs with best_of_int
    # mapped through BEST_OF_MAP_COUNT.
    path = tmp_path / "fixtures.json"
    _write_json(
        path,
        {
            "fixtures": [
                {
                    "match_id": "1",
                    "event": "E1",
                    "scheduled_at": "2026-09-13T10:00:00",
                    "best_of": "Bo3",
                    "team_a_id": "397",
                    "team_b_id": "6392",
                },
                {
                    "match_id": "2",
                    "event": "E2",
                    "scheduled_at": "2026-09-14T10:00:00",
                    "best_of": "Bo5",
                    "team_a_id": "474",
                    "team_b_id": "2593",
                },
            ]
        },
    )
    as_of = datetime.fromisoformat("2026-08-01T00:00:00")
    specs, stats = ep.read_fixtures(path, as_of)
    assert [spec.match_id for spec in specs] == ["1", "2"]
    assert specs[0].best_of_int == 3
    assert specs[1].best_of_int == 5
    assert specs[0].best_of == "Bo3"
    assert specs[1].best_of == "Bo5"
    assert stats.n_records == 2
    assert stats.n_dropped_past == 0
    assert stats.n_invalid == 0
    assert stats.invalid_ids == ()


@pytest.mark.parametrize(
    ("bad_record", "expected_invalid_id"),
    [
        # missing required key (match_id absent)
        (
            {
                "event": "E",
                "scheduled_at": "2026-09-13T10:00:00",
                "best_of": "Bo3",
                "team_a_id": "397",
                "team_b_id": "6392",
            },
            "<unreadable>",
        ),
        # blank value (team_a_id is whitespace only)
        (
            {
                "match_id": "1",
                "event": "E",
                "scheduled_at": "2026-09-13T10:00:00",
                "best_of": "Bo3",
                "team_a_id": "   ",
                "team_b_id": "6392",
            },
            "1",
        ),
        # unknown best_of
        (
            {
                "match_id": "1",
                "event": "E",
                "scheduled_at": "2026-09-13T10:00:00",
                "best_of": "Bo7",
                "team_a_id": "397",
                "team_b_id": "6392",
            },
            "1",
        ),
        # unparseable scheduled_at
        (
            {
                "match_id": "1",
                "event": "E",
                "scheduled_at": "not-a-date",
                "best_of": "Bo3",
                "team_a_id": "397",
                "team_b_id": "6392",
            },
            "1",
        ),
        # timezone-aware scheduled_at
        (
            {
                "match_id": "1",
                "event": "E",
                "scheduled_at": "2026-09-13T10:00:00+00:00",
                "best_of": "Bo3",
                "team_a_id": "397",
                "team_b_id": "6392",
            },
            "1",
        ),
    ],
)
def test_read_fixtures_one_invalid_record_excluded(
    tmp_path, bad_record, expected_invalid_id
):
    # Each bad record becomes one counted invalid record (not a raise)
    # while the sibling survives.
    good = {
        "match_id": "2",
        "event": "E2",
        "scheduled_at": "2026-09-14T10:00:00",
        "best_of": "Bo5",
        "team_a_id": "474",
        "team_b_id": "2593",
    }
    path = tmp_path / "fixtures.json"
    _write_json(path, {"fixtures": [bad_record, good]})
    as_of = datetime.fromisoformat("2026-08-01T00:00:00")
    specs, stats = ep.read_fixtures(path, as_of)
    assert [spec.match_id for spec in specs] == ["2"]
    assert stats.n_records == 2
    assert stats.n_invalid == 1
    assert stats.n_dropped_past == 0
    assert stats.invalid_ids == (expected_invalid_id,)


def test_read_fixtures_ignores_unknown_extra_keys(tmp_path):
    # D2: unknown extra keys are ignored, not rejected.
    record = {
        "match_id": "1",
        "event": "E",
        "scheduled_at": "2026-09-13T10:00:00",
        "best_of": "Bo3",
        "team_a_id": "397",
        "team_b_id": "6392",
        "event_id": "x",
        "stage": "y",
        "vlr_url": "https://example.com/event/1",
    }
    path = tmp_path / "fixtures.json"
    _write_json(path, {"fixtures": [record]})
    specs, stats = ep.read_fixtures(
        path, datetime.fromisoformat("2026-08-01T00:00:00")
    )
    assert len(specs) == 1
    assert stats.n_invalid == 0
    assert specs[0].match_id == "1"
    assert not hasattr(specs[0], "event_id")


def test_read_fixtures_drops_past_and_keeps_exact_as_of(tmp_path):
    # D9: scheduled_at < as_of is dropped (strictly); exactly at as_of
    # is kept.
    as_of = datetime.fromisoformat("2026-09-13T10:00:00")
    path = tmp_path / "fixtures.json"
    _write_json(
        path,
        {
            "fixtures": [
                {
                    "match_id": "past",
                    "event": "E",
                    "scheduled_at": "2026-09-12T10:00:00",
                    "best_of": "Bo3",
                    "team_a_id": "397",
                    "team_b_id": "6392",
                },
                {
                    "match_id": "exact",
                    "event": "E",
                    "scheduled_at": "2026-09-13T10:00:00",
                    "best_of": "Bo3",
                    "team_a_id": "397",
                    "team_b_id": "6392",
                },
            ]
        },
    )
    specs, stats = ep.read_fixtures(path, as_of)
    assert [spec.match_id for spec in specs] == ["exact"]
    assert stats.n_dropped_past == 1
    assert stats.n_invalid == 0


def test_read_fixtures_missing_file_raises(tmp_path):
    # FileNotFoundError propagates unchanged (the "create the file
    # first" signal), never wrapped.
    with pytest.raises(FileNotFoundError):
        ep.read_fixtures(
            tmp_path / "nope.json",
            datetime.fromisoformat("2026-08-01T00:00:00"),
        )


def test_read_fixtures_malformed_json_raises(tmp_path):
    path = tmp_path / "fixtures.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ep.FixtureFileError):
        ep.read_fixtures(path, datetime.fromisoformat("2026-08-01T00:00:00"))


def test_read_fixtures_top_level_list_raises(tmp_path):
    path = tmp_path / "fixtures.json"
    _write_json(path, [{"match_id": "1"}])
    with pytest.raises(ep.FixtureFileError):
        ep.read_fixtures(path, datetime.fromisoformat("2026-08-01T00:00:00"))


def test_read_fixtures_missing_fixtures_key_raises(tmp_path):
    path = tmp_path / "fixtures.json"
    _write_json(path, {"other": []})
    with pytest.raises(ep.FixtureFileError, match="fixtures"):
        ep.read_fixtures(path, datetime.fromisoformat("2026-08-01T00:00:00"))


def test_read_fixtures_fixtures_not_a_list_raises(tmp_path):
    path = tmp_path / "fixtures.json"
    _write_json(path, {"fixtures": {"match_id": "1"}})
    with pytest.raises(ep.FixtureFileError, match="list"):
        ep.read_fixtures(path, datetime.fromisoformat("2026-08-01T00:00:00"))


# --------------------------------------------------------------------------
# Assembly (D4/D5)
# --------------------------------------------------------------------------

_FIXTURE_KEYS = {
    "match_id",
    "event",
    "event_id",
    "event_key",
    "in_home_window",
    "scheduled_at",
    "best_of",
    "best_of_int",
    "bo5_unvalidated",
    "team_a",
    "team_b",
    "outcome_order",
    "scoreline_labels",
    "overall",
    "top_vetos",
    "coverage_mass",
    "map_leverage",
    "narrative",
    "status",
    "data_backing",
    "veto_impact",
}


def test_build_fixture_exact_sixteen_keys():
    # Exactly the twenty-one schema-required keys; identity fields
    # verbatim from the spec; the event keys are provisional (event_id
    # None, the fallback event_key, in_home_window False); status is
    # upcoming; narrative is the decline headline for an empty listing;
    # map_leverage [] for an empty listing; the v7 display keys carry
    # provisional values (data_backing None, veto_impact high for the
    # 0.2 mean_band_width).
    result = _make_result()
    spec = _make_spec("1")
    fixture = ep.build_fixture(result, spec, _team_names())
    assert set(fixture) == _FIXTURE_KEYS
    assert fixture["status"] == "upcoming"
    assert fixture["narrative"] == "Team A is favoured at 70%."
    assert fixture["bo5_unvalidated"] is False
    assert fixture["best_of_int"] == 3
    assert fixture["best_of_int"] == len(fixture["outcome_order"]) - 1
    assert fixture["match_id"] == "1"
    assert fixture["event"] == "Example Event"
    assert fixture["event_id"] is None
    assert fixture["event_key"].startswith("n-example-event-")
    assert fixture["in_home_window"] is False
    assert fixture["scheduled_at"] == "2026-09-13T10:00:00"
    assert fixture["best_of"] == "Bo3"
    assert fixture["map_leverage"] == []
    assert fixture["data_backing"] is None
    assert fixture["veto_impact"] == "high"


@pytest.mark.parametrize(
    ("best_of", "best_of_int", "flag"),
    [("Bo1", 1, False), ("Bo3", 3, False), ("Bo5", 5, True)],
)
def test_build_fixture_bo5_flag(best_of, best_of_int, flag):
    # D5: bo5_unvalidated is best_of_int == 5, never a corpus count.
    series = _make_series([0.1] * (best_of_int + 1), best_of_int)
    result = _make_result(series=series)
    spec = _make_spec("1", best_of=best_of, best_of_int=best_of_int)
    fixture = ep.build_fixture(result, spec, _team_names())
    assert fixture["bo5_unvalidated"] is flag
    assert fixture["best_of_int"] == best_of_int
    assert len(fixture["outcome_order"]) == best_of_int + 1


# --------------------------------------------------------------------------
# Narrative (P20)
# --------------------------------------------------------------------------


def _narrative_three_entry_result():
    """Build a result whose map-leverage table has eligible maps.

    Three ranked entries play overlapping-but-not-identical map sets, so
    ``Lotus``/``Pearl``/``Sunset`` each reach ``n_vetos_backing`` 2
    (non-degenerate, above the minimum) and the narrative leaves the
    decline branch. Used to prove that explicit thresholds change the
    branch.

    Returns:
        A synthetic top-level result with three ranked entries.

    Raises:
        Nothing.
    """
    pearl = tuple(
        SimulatedVetoAction(index, team, action, map_name)
        for index, team, action, map_name in [
            (0, "A", "ban", "Haven"),
            (1, "B", "ban", "Lotus"),
            (2, "A", "pick", "Pearl"),
            (3, "B", "pick", "Split"),
            (4, "A", "ban", "Summit"),
            (5, "B", "ban", "Abyss"),
            (6, None, "decider", "Sunset"),
        ]
    )
    third = tuple(
        SimulatedVetoAction(index, team, action, map_name)
        for index, team, action, map_name in [
            (0, "A", "ban", "Haven"),
            (1, "B", "ban", "Sunset"),
            (2, "A", "pick", "Lotus"),
            (3, "B", "pick", "Pearl"),
            (4, "A", "ban", "Abyss"),
            (5, "B", "ban", "Summit"),
            (6, None, "decider", "Split"),
        ]
    )
    greedy = _make_ranked_entry(
        _make_actions("Ascent"),
        _make_series((0.5, 0.25, 0.125, 0.125), 3),
        veto_probability=0.5,
    )
    pearl_entry = _make_ranked_entry(
        pearl,
        _make_series((0.125, 0.25, 0.375, 0.25), 3),
        veto_probability=0.25,
    )
    third_entry = _make_ranked_entry(
        third,
        _make_series((0.5, 0.25, 0.125, 0.125), 3),
        veto_probability=0.25,
    )
    return _make_result(
        series=_make_series((0.4, 0.3, 0.2, 0.1), 3),
        top_vetos=(greedy, pearl_entry, third_entry),
    )


def test_build_fixture_narrative_matches_generator():
    # D2/D4: build_fixture fills narrative by calling build_narrative on
    # the assembled fourteen-key dict with the loaded thresholds.
    result = _make_result()
    fixture = ep.build_fixture(result, _make_spec("1"), _team_names())
    assert fixture["narrative"] != ""
    assert fixture["narrative"] == narrative.build_narrative(
        fixture, narrative.load_thresholds()
    )


def test_build_fixture_explicit_thresholds_change_branch():
    # D4: passing explicit thresholds is honoured — swing_min=0.99 turns
    # the range branch into little effect for the same result.
    result = _narrative_three_entry_result()
    default = ep.build_fixture(result, _make_spec("1"), _team_names())
    forced = ep.build_fixture(
        result,
        _make_spec("1"),
        _team_names(),
        thresholds=narrative.NarrativeThresholds(
            min_vetos_backing=2, flip_min_p_played=0.25, swing_min=0.99
        ),
    )
    assert default["narrative"] == (
        "Team A is favoured at 70%. Across the 3 most likely vetos, "
        "the odds for Team A range from 38% to 75%."
    )
    assert forced["narrative"] == (
        "Team A is favoured at 70%. The veto has little effect on the "
        "outcome."
    )


def test_main_broken_narrative_config_aborts_before_predict(
    tmp_path, monkeypatch
):
    # D4: load_thresholds runs once before the loop, so a broken config
    # aborts before any predict call.
    stub = _StubPredictor(results=[_make_result()])
    fixtures_path = tmp_path / "fixtures.json"
    _write_json(fixtures_path, {"fixtures": [_good_record()]})
    monkeypatch.setattr(
        ep.evaluate,
        "load_matches_table",
        partial(_load_matches_table_stub, _stub_matches_df()),
    )
    monkeypatch.setattr(ep.predict, "Predictor", stub)

    def boom():
        raise ep.ConfigError("narrative config broken")

    monkeypatch.setattr(ep.narrative, "load_thresholds", boom)
    with pytest.raises(ep.ConfigError, match="broken"):
        ep.main(
            [
                "--output-dir", str(tmp_path),
                "--version", "v1",
                "--tracked-events",
                str(tmp_path / "no_such_tracked_events.json"),
                "--fixtures", str(fixtures_path),
                "--branding-overrides",
                str(tmp_path / "no_such_overrides.json"),
                "--logo-root",
                str(tmp_path / "no_such_logo_root"),
            ]
        )
    assert stub.calls == []


# --------------------------------------------------------------------------
# Schema round-trip
# --------------------------------------------------------------------------


def test_full_artifact_validates_and_round_trips_json():
    # A fully assembled artifact (two fixtures, from stubs) validates
    # and survives json.dumps -> json.loads unchanged (JSON-native).
    entry = _make_ranked_entry(
        _make_actions("Ascent"), _make_series((0.2, 0.3, 0.3, 0.2), 3)
    )
    result = _make_result(top_vetos=(entry,))
    fixture1 = ep.build_fixture(result, _make_spec("1"), _team_names())
    fixture2 = ep.build_fixture(result, _make_spec("2"), _team_names())
    knobs = {"n_samples": 30, "seed": 5, "ci_level": 0.9, "top_n": 10}
    artifact = ep.build_artifact(
        [fixture1, fixture2],
        generated_at="2026-09-13T10:00:00",
        model_version="abc1234",
        dataset_version="v1",
        knobs=knobs,
        intervals_present=False,
    )
    assert contract.validate_artifact(artifact) is None
    assert json.loads(json.dumps(artifact)) == artifact
    assert artifact["metrics"] == {}
    assert artifact["knobs"] == knobs
    assert set(artifact) == {
        "contract_version",
        "generated_at",
        "model_version",
        "dataset_version",
        "knobs",
        "intervals_present",
        "fixtures",
        "results",
        "metrics",
        "events",
        "home",
        "display_levels",
    }
    assert artifact["contract_version"] == contract.CONTRACT_VERSION
    assert contract.CONTRACT_VERSION == 7
    assert artifact["display_levels"] == levels.display_levels()
    assert artifact["results"] == []


# --------------------------------------------------------------------------
# Golden-file test (P7a)
# --------------------------------------------------------------------------

# One fixed two-fixture dataset (one Bo3, one Bo5) through the full
# ep.main path — read_fixtures, the per-fixture loop, build_fixture /
# build_artifact, the atomic write — pinned field-for-field against a
# checked-in expected artifact (tests/fixtures/export_golden_artifact.json)
# instead of spot-asserted, so an extra/renamed/dropped key, a swapped
# outcome_order/scoreline_labels pairing, or a wrong derived quantity
# fails the instant it appears (a cheaper net than the slow real-v1
# smoke test, and it reaches the same schema↔dataclass binding). The
# expected file is ~570 lines of JSON, too large to read comfortably
# inline, so it lives beside the scraper HTML fixtures and is loaded +
# compared with ``==`` (the repo's equality convention); it was generated
# once from this exact dataset with every derived value hand-verified at
# generation time, and must only change when the export contract
# intentionally changes. The dataset deliberately gives one per-map
# record non-null intervals (Ascent below) — every other stub dataset in
# this file leaves them null — which is what drives the artifact-level
# intervals_present flag to True, the §14 risk-row assertion.


def _golden_pearl_actions():
    """Build the fixed second veto sequence for the golden dataset.

    :func:`_make_actions` always picks Lotus/Split (its pick steps sit
    at fixed list indices), so two stub listings built from it would
    play identical maps and ``compute_map_leverage`` would see only
    degenerate maps and export ``[]``. This hand-rolled variant bans
    Haven/Lotus and picks Pearl/Split instead, so the golden listing's
    played-map sets differ and the exported ``map_leverage`` rows are
    exercised through ``ep.main`` rather than only in P4's own tests.

    Args:
        Nothing.

    Returns:
        A 7-tuple of :class:`SimulatedVetoAction` records in the Bo3
        shape ``ban, ban, pick, pick, ban, ban, decider`` with team ids
        alternating ``"A"``/``"B"`` by step parity and ``team=None`` on
        the decider: Haven/Lotus banned, Pearl/Split picked, Summit/
        Abyss banned, Sunset forced as the decider.

    Raises:
        Nothing.
    """
    steps = [
        (0, "A", "ban", "Haven"),
        (1, "B", "ban", "Lotus"),
        (2, "A", "pick", "Pearl"),
        (3, "B", "pick", "Split"),
        (4, "A", "ban", "Summit"),
        (5, "B", "ban", "Abyss"),
        (6, None, "decider", "Sunset"),
    ]
    return tuple(
        SimulatedVetoAction(index, team, action, map_name)
        for index, team, action, map_name in steps
    )


def test_main_golden_file_exact_artifact(tmp_path, monkeypatch):
    # P7a's golden-file test: a fixed Bo3 + Bo5 dataset through the
    # full ep.main path, compared field-for-field with the golden JSON.
    records = [
        {
            "match_id": "9001",
            "event": "Golden Event 1",
            "scheduled_at": "2026-09-13T10:00:00",
            "best_of": "Bo3",
            "team_a_id": "A",
            "team_b_id": "B",
        },
        {
            "match_id": "9002",
            "event": "Golden Event 2",
            "scheduled_at": "2026-09-14T10:00:00",
            "best_of": "Bo5",
            "team_a_id": "A",
            "team_b_id": "B",
        },
    ]
    per_map_bo3 = (
        _make_per_map(
            (0.5, 0.125, 0.125, 0.25),
            map_name="Ascent",
            interval_low=(0.375, 0.0, 0.0, 0.125),
            interval_high=(0.625, 0.25, 0.25, 0.375),
            n_games_backing=12,
        ),
        _make_per_map(
            (0.375, 0.125, 0.25, 0.25),
            map_name="Haven",
            n_games_backing=9,
        ),
    )
    ranked_greedy = _make_ranked_entry(
        _make_actions(),
        _make_series((0.5, 0.25, 0.125, 0.125), 3),
        veto_probability=0.5,
    )
    ranked_pearl = _make_ranked_entry(
        _golden_pearl_actions(),
        _make_series((0.125, 0.25, 0.375, 0.25), 3),
        veto_probability=0.25,
    )
    result_bo3 = _make_result(
        predicted_veto=_make_actions(),
        per_map=per_map_bo3,
        series=_make_series((0.375, 0.25, 0.25, 0.125), 3),
        top_vetos=(ranked_greedy, ranked_pearl),
    )
    per_map_bo5 = (
        _make_per_map(
            (0.25, 0.25, 0.25, 0.25),
            map_name="Split",
            n_games_backing=6,
        ),
    )
    ranked_bo5 = _make_ranked_entry(
        _golden_pearl_actions(),
        _make_series((0.125, 0.125, 0.125, 0.25, 0.25, 0.125), 5),
        veto_probability=0.75,
    )
    result_bo5 = _make_result(
        per_map=per_map_bo5,
        series=_make_series((0.25, 0.25, 0.125, 0.125, 0.125, 0.125), 5),
        top_vetos=(ranked_bo5,),
    )
    stub = _StubPredictor(results=[result_bo3, result_bo5])
    argv = [
        "--as-of-date", "2026-09-01T00:00:00",
        "--top-n", "3",
        "--n-samples", "40",
        "--seed", "7",
        "--ci-level", "0.85",
    ]
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    forecast_fixture = ep.build_fixture(
        result_bo3,
        _make_spec(
            "9101",
            event="Golden Event 1",
            scheduled_at="2026-09-10T11:00:00",
        ),
        _team_names(),
    )
    forecast_artifact = {
        "generated_at": "2026-09-09T00:00:00",
        "model_version": "golden-model",
        "dataset_version": "v1",
    }
    entry = forecast_log.build_entry(
        forecast_artifact, forecast_fixture
    )
    (version_dir / "forecast_log.jsonl").write_text(
        json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    golden_maps = [
        {
            "match_id": "9101",
            "map_index": 0,
            "map_name": "Ascent",
            "team1_score": 13,
            "team2_score": 5,
        },
        {
            "match_id": "9101",
            "map_index": 1,
            "map_name": "Haven",
            "team1_score": 14,
            "team2_score": 12,
        },
        {
            "match_id": "9101",
            "map_index": 2,
            "map_name": "Lotus",
            "team1_score": 10,
            "team2_score": 13,
        },
        {
            "match_id": "9102",
            "map_index": 0,
            "map_name": "Ascent",
            "team1_score": 5,
            "team2_score": 13,
        },
        {
            "match_id": "9102",
            "map_index": 1,
            "map_name": "Haven",
            "team1_score": 9,
            "team2_score": 13,
        },
    ]
    for map_row in golden_maps:
        map_row["winner"] = (
            "A"
            if map_row["team1_score"] > map_row["team2_score"]
            else "B"
        )
    pd.DataFrame(golden_maps).to_parquet(
        version_dir / "maps.parquet", index=False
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
        "Haven",
        "Lotus",
        "Split",
        "Summit",
        "Abyss",
        "Sunset",
    )
    veto_rows = []
    for index, action in enumerate(veto_sequence):
        if action == "decider":
            tag = None
        else:
            tag = "TA" if index % 2 == 0 else "TB"
        veto_rows.append(
            {
                "match_id": "9101",
                "step_index": index,
                "team": tag,
                "action": action,
                "map_name": veto_maps[index],
            }
        )
    pd.DataFrame(veto_rows).to_parquet(
        version_dir / "veto_actions.parquet", index=False
    )
    matches_df = pd.DataFrame(
        [
            {
                "match_id": "0",
                "event_name": "Stub Event",
                "status": "completed",
                "date": "2026-01-01",
                "team1_id": "A",
                "team1_name": "Team A",
                "team2_id": "B",
                "team2_name": "Team B",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
            },
            {
                "match_id": "9101",
                "event_name": "Golden Event 1",
                "status": "completed",
                "date": "2026-09-10T11:00:00",
                "team1_id": "A",
                "team1_name": "Team A",
                "team2_id": "B",
                "team2_name": "Team B",
                "team1_score": 2,
                "team2_score": 1,
                "best_of": "Bo3",
            },
            {
                "match_id": "9102",
                "event_name": "Golden Champions",
                "status": "completed",
                "date": "2026-09-11T11:00:00",
                "team1_id": "A",
                "team1_name": "Team A",
                "team2_id": "B",
                "team2_name": "Team B",
                "team1_score": 0,
                "team2_score": 2,
                "best_of": "Bo3",
            },
        ]
    )
    monkeypatch.setattr(
        ep.results,
        "load_results_scope",
        lambda: ("Golden Champions",),
    )
    monkeypatch.setattr(
        ep.veto_evaluation,
        "TEAM_ABBREVIATION_TO_ID",
        {"TA": "A", "TB": "B"},
    )
    _write_json(
        version_dir / "team_branding.json",
        {
            "schema_version": 1,
            "teams": {
                "A": {
                    "status": "ok",
                    "tag": "TA",
                    "logo_path": "logos/A.png",
                    "primary": "#ce0037",
                    "secondary": None,
                }
            },
        },
    )
    overrides_path = tmp_path / "team_branding_overrides.json"
    _write_json(
        overrides_path,
        {
            "schema_version": 1,
            "teams": {
                "B": {
                    "name": "Team B",
                    "reason": "golden clash test",
                    "primary": "#e2012d",
                    "tag": "TB",
                }
            },
        },
    )
    registry_path = tmp_path / "tracked_events.json"
    _write_json(
        registry_path,
        {
            "schema_version": 1,
            "events": [
                {
                    "id": 9901,
                    "slug": "golden-event-1",
                    "name": "Golden Event 1",
                    "region": "emea",
                    "kind": "regional",
                    "season": 2026,
                    "status": "ongoing",
                    "source": "pinned",
                }
            ],
        },
    )
    argv = argv + [
        "--branding-overrides",
        str(overrides_path),
        "--tracked-events",
        str(registry_path),
    ]
    _run_export_main(
        tmp_path,
        monkeypatch,
        records,
        argv,
        stub,
        matches_df=matches_df,
    )

    # Read the artifact back from disk (the same path a real run takes,
    # including the D15 atomic write) rather than reaching into ep.
    artifact_path = tmp_path / "v1" / "predictions.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    golden_path = (
        Path(__file__).parent / "fixtures" / "export_golden_artifact.json"
    )
    golden = json.loads(golden_path.read_text(encoding="utf-8"))

    # (a) The golden run binds to P1's schema, same as every other
    # exported artifact in this file.
    assert contract.validate_artifact(artifact) is None
    # (b) JSON-native round trip, same convention as the schema test.
    assert json.loads(json.dumps(artifact)) == artifact
    # (c) The §14 risk-row assertion by name: the Ascent per-map record
    # above carries non-null interval bands, so the artifact-level flag
    # must be True (every other stub dataset here leaves it False).
    assert artifact["intervals_present"] is True
    # (d) The golden assertion: every top-level key, every Fixture key,
    # and every nested RankedVeto / PerMap / VetoAction entry equals
    # the checked-in expected artifact exactly.
    # generated_at pins to the fixed --as-of-date, model_version to the
    # sidecar reader's "unstamped" fallback (no sidecar in tmp_path),
    # and knobs to the five fixed literals above.
    assert artifact == golden
    # (e) metrics stay pinned at their decision-D placeholder and each
    # narrative equals the P20 headline for that fixture (full equality
    # already covers them, but keep explicit pins so an accidental wrong
    # write fails readably here).
    assert artifact["metrics"] == {}
    assert all(
        f["narrative"] == "Team A is favoured at 63%."
        for f in artifact["fixtures"]
    )
    # (f) Results: 9102 (dated later) sorts first; 9101 carries the
    # frozen live forecast with provenance from its log entry; 9102 is
    # a no-forecast match and is never dropped.
    assert [r["match_id"] for r in artifact["results"]] == [
        "9102",
        "9101",
    ]
    record_9101 = artifact["results"][1]
    assert record_9101["forecast"]["forecast_kind"] == "live"
    assert (
        record_9101["forecast"]["cutoff"] == "2026-09-09T00:00:00"
    )
    assert record_9101["forecast"]["logged_at"] == "2026-09-09T00:00:00"
    assert record_9101["comparison"]["correct_winner"] is True
    assert (
        record_9101["comparison"]["veto_steps_matched"] == 7
    )
    assert record_9101["comparison"]["actual_veto_rank"] == 1
    assert [
        m["outcome_label"] for m in record_9101["result"]["maps"]
    ] == ["A-regulation", "A-OT", "B-regulation"]
    record_9102 = artifact["results"][0]
    assert record_9102["forecast"] is None
    assert record_9102["comparison"] is None
    assert record_9102["no_forecast_reason"] == "no_logged_forecast"
    # (g) v7 display levels: both fixtures and the present forecast have
    # non-null data_backing computed from the raw-id fallback tables
    # (one prior completed match, zero prior maps -> no_history, both
    # cold-start) and veto_impact high for the 0.2 mean band width.
    assert artifact["display_levels"] == levels.display_levels()
    for fixture in artifact["fixtures"]:
        assert fixture["data_backing"] == {
            "level": "no_history",
            "team_a": {"matches": 1, "maps": 0, "cold_start": True},
            "team_b": {"matches": 1, "maps": 0, "cold_start": True},
            "cold_start": True,
        }
        assert fixture["veto_impact"] == "high"
    assert record_9101["forecast"]["data_backing"] == {
        "level": "no_history",
        "team_a": {"matches": 1, "maps": 0, "cold_start": True},
        "team_b": {"matches": 1, "maps": 0, "cold_start": True},
        "cold_start": True,
    }
    assert record_9101["forecast"]["veto_impact"] == "high"
    assert record_9102["result"]["winner"] == "b"


# --------------------------------------------------------------------------
# Metrics block (P21a)
# --------------------------------------------------------------------------


def _metrics_summary(model_version="abc1234"):
    """Return a minimal, shape-valid metrics summary dict.

    Args:
        model_version: The ``model_version`` provenance string.

    Returns:
        A dict matching :func:`presentation.metrics.validate_metrics_summary`.

    Raises:
        Nothing.
    """
    return {
        "schema_version": 1,
        "dataset_version": "v1",
        "model_version": model_version,
        "summarized_at": "2026-09-15T00:00:00",
        "source_reports": list(metrics.SOURCE_REPORTS),
        "per_map": {
            "n_eval": 35,
            "model": {
                "mean_rps": 0.12,
                "mean_log_loss": 0.45,
                "marginal_binary_accuracy": 0.71,
            },
            "baseline": {
                "mean_rps": 0.13,
                "mean_log_loss": 0.48,
                "marginal_binary_accuracy": 0.68,
            },
        },
        "series": {
            "n_eval": 15,
            "two_stage": {
                "mean_rps": 0.20,
                "mean_log_loss": 0.55,
                "marginal_binary_accuracy": 0.60,
            },
            "flat_baseline": {
                "mean_rps": 0.22,
                "mean_log_loss": 0.58,
                "marginal_binary_accuracy": 0.53,
            },
            "n_samples": 50,
            "seed": 2026,
            "match_accuracy_se": 0.126,
        },
        "veto": {
            "ban": {
                "n_steps": 20,
                "model": {
                    "mean_cross_entropy": 1.2,
                    "top1_accuracy": 0.5,
                    "top3_accuracy": 0.8,
                },
                "baseline": {
                    "mean_cross_entropy": 1.5,
                    "top1_accuracy": 0.4,
                    "top3_accuracy": 0.7,
                },
            },
            "pick": {
                "n_steps": 18,
                "model": {
                    "mean_cross_entropy": 1.1,
                    "top1_accuracy": 0.55,
                    "top3_accuracy": 0.85,
                },
                "baseline": {
                    "mean_cross_entropy": 1.4,
                    "top1_accuracy": 0.45,
                    "top3_accuracy": 0.75,
                },
            },
        },
    }


def _write_metrics_summary(tmp_path, summary, version="v1"):
    """Write a metrics summary dict to ``tmp_path/<v>/metrics_summary.json``.

    Args:
        tmp_path: The pytest temporary directory.
        summary: The summary dict to serialize.
        version: The version subdirectory name.

    Returns:
        The path written.

    Raises:
        OSError: If the file cannot be written.
    """
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    path = version_dir / metrics.SUMMARY_FILENAME
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def _write_model_form_sidecar(tmp_path, name, version="v1"):
    """Write a minimal valid ``model_form.json`` sidecar.

    Args:
        tmp_path: The pytest temporary directory.
        name: The model-form name recorded in ``model_form.name``.
        version: The version subdirectory name.

    Returns:
        The path written.

    Raises:
        OSError: If the file cannot be written.
    """
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    path = version_dir / "model_form.json"
    path.write_text(
        json.dumps(
            {
                "artifact": "model_form",
                "schema": 1,
                "feature_names": [],
                "region_spec": {},
                "model_form": {"name": name},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _write_provenance_sidecar(tmp_path, git_sha, version="v1"):
    """Write a model_provenance.json sidecar with a git SHA.

    Args:
        tmp_path: The pytest temporary directory.
        git_sha: The ``git_sha`` value to stamp.
        version: The version subdirectory name.

    Returns:
        The path written.

    Raises:
        OSError: If the file cannot be written.
    """
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    path = version_dir / "model_provenance.json"
    path.write_text(json.dumps({"git_sha": git_sha}), encoding="utf-8")
    return path


def test_main_absent_metrics_summary_logs_warning(
    tmp_path, monkeypatch, caplog
):
    # Absent summary -> metrics {} plus one WARNING naming the summary file.
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(tmp_path, monkeypatch, [_good_record()], [], stub)
    artifact_path = tmp_path / "v1" / "predictions.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["metrics"] == {}
    assert "metrics_summary.json" in caplog.text


def test_main_present_metrics_summary_is_embedded(tmp_path, monkeypatch):
    # Present summary -> metrics equals the file content and validates.
    summary = _metrics_summary()
    _write_metrics_summary(tmp_path, summary)
    stub = _StubPredictor(results=[_make_result()])
    _run_export_main(tmp_path, monkeypatch, [_good_record()], [], stub)
    artifact_path = tmp_path / "v1" / "predictions.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["metrics"] == summary
    assert contract.validate_artifact(artifact) is None


def test_main_malformed_metrics_summary_raises(tmp_path, monkeypatch):
    # A present-but-shape-invalid summary aborts the export.
    _write_metrics_summary(tmp_path, {"schema_version": 2})
    stub = _StubPredictor(results=[_make_result()])
    with pytest.raises(ValueError):
        _run_export_main(tmp_path, monkeypatch, [_good_record()], [], stub)


def test_main_metrics_summary_string_metric_raises(tmp_path, monkeypatch):
    # A present summary with a non-numeric metric value aborts the export
    # (finding 1: value validation, not just key sets).
    summary = _metrics_summary()
    summary["per_map"]["model"]["mean_rps"] = "x"
    _write_metrics_summary(tmp_path, summary)
    stub = _StubPredictor(results=[_make_result()])
    with pytest.raises(ValueError):
        _run_export_main(tmp_path, monkeypatch, [_good_record()], [], stub)


def test_main_metrics_model_version_mismatch_warns(
    tmp_path, monkeypatch, caplog
):
    # A mismatched model_version warns but still emits the metrics.
    _write_provenance_sidecar(tmp_path, "abc1234")
    _write_metrics_summary(
        tmp_path, _metrics_summary(model_version="deadbeef")
    )
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(tmp_path, monkeypatch, [_good_record()], [], stub)
    artifact_path = tmp_path / "v1" / "predictions.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["metrics"]["model_version"] == "deadbeef"
    assert "differs from the artifact" in caplog.text


def test_main_metrics_unstamped_skips_mismatch_warning(
    tmp_path, monkeypatch, caplog
):
    # When the summary is unstamped (or the artifact is), no mismatch
    # warning is emitted.
    _write_provenance_sidecar(tmp_path, "abc1234")
    _write_metrics_summary(
        tmp_path, _metrics_summary(model_version="unstamped")
    )
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(tmp_path, monkeypatch, [_good_record()], [], stub)
    assert "differs from the artifact" not in caplog.text


# --------------------------------------------------------------------------
# End-to-end main() with stubs
# --------------------------------------------------------------------------


def _good_record(match_id="1"):
    """Return one valid, near-future fixture record.

    Args:
        match_id: The match id for the record.

    Returns:
        A six-key dict with teams A/B and a Bo3 series.

    Raises:
        Nothing.
    """
    return {
        "match_id": match_id,
        "event": "Example Event",
        "scheduled_at": "2026-09-13T10:00:00",
        "best_of": "Bo3",
        "team_a_id": "A",
        "team_b_id": "B",
    }


def test_main_end_to_end_writes_and_records_calls(tmp_path, monkeypatch):
    # One Predictor construction (with bootstrap_models never passed —
    # D10), one predict per kept fixture with map_pool equal to the
    # real config's era pool for the fixture's scheduled_at (task 134
    # D2) / the shared as-of / the --top-n value; artifact validates
    # and carries generated_at == --as-of-date.
    stub = _StubPredictor(results=[_make_result(), _make_result()])
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1"), _good_record("2")],
        [
            "--as-of-date", "2026-09-01T00:00:00",
            "--n-samples", "5",
            "--seed", "99",
            "--ci-level", "0.8",
            "--top-n", "7",
        ],
        stub,
    )
    assert len(stub.construction_kwargs) == 1
    ctor = stub.construction_kwargs[0]
    assert ctor["version"] == "v1"
    assert ctor["n_samples"] == 5
    assert ctor["seed"] == 99
    assert ctor["ci_level"] == pytest.approx(0.8)
    assert "bootstrap_models" not in ctor
    assert len(stub.calls) == 2
    expected_pool = list(
        load_config()
        .era_as_of(datetime.fromisoformat(_good_record()["scheduled_at"]))
        .map_pool
    )
    for call in stub.calls:
        (
            team_a, team_b, best_of, map_pool, as_of_date, top_n,
            event_name, series_stage,
        ) = call
        assert (team_a, team_b, best_of) == ("A", "B", "Bo3")
        assert map_pool == expected_pool
        assert as_of_date == "2026-09-01T00:00:00"
        assert top_n == 7
        assert event_name == "Example Event"
        assert series_stage is None

    artifact_path = tmp_path / "v1" / "predictions.json"
    assert artifact_path.exists()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    contract.validate_artifact(artifact)
    assert artifact["generated_at"] == "2026-09-01T00:00:00"
    assert artifact["dataset_version"] == "v1"
    assert len(artifact["fixtures"]) == 2
    assert artifact["knobs"] == {
        "n_samples": 5,
        "seed": 99,
        "ci_level": 0.8,
        "top_n": 7,
    }


# The optional series_stage key is parsed and normalised.
def test_parse_fixture_record_series_stage_optional():
    base = {
        "match_id": "1",
        "event": "VCT 2026: EMEA Stage 2",
        "scheduled_at": "2026-09-13T10:00:00",
        "best_of": "Bo5",
        "team_a_id": "A",
        "team_b_id": "B",
    }
    assert ep.parse_fixture_record(base).series_stage is None
    assert ep.parse_fixture_record(
        dict(base, series_stage=None)
    ).series_stage is None
    assert ep.parse_fixture_record(
        dict(base, series_stage=" Playoffs:  Grand Final ")
    ).series_stage == "Playoffs: Grand Final"
    assert ep.parse_fixture_record(
        dict(base, series_stage="  ")
    ).series_stage is None


# A non-string, non-null series_stage is rejected.
def test_parse_fixture_record_series_stage_bad_type():
    record = {
        "match_id": "1",
        "event": "VCT 2026: EMEA Stage 2",
        "scheduled_at": "2026-09-13T10:00:00",
        "best_of": "Bo5",
        "team_a_id": "A",
        "team_b_id": "B",
        "series_stage": 5,
    }
    with pytest.raises(
        ep.InvalidFixtureError, match="'series_stage' must be a string"
    ):
        ep.parse_fixture_record(record)


# export_fixtures forwards each fixture's series_stage to predict.
def test_export_forwards_series_stage_to_predict():
    stub = _StubPredictor(results=[_make_result(), _make_result()])
    specs = [
        _make_spec("1", series_stage="Playoffs: Grand Final"),
        _make_spec("2"),
    ]
    fixtures, failures, _present = ep.export_fixtures(
        stub,
        specs,
        _team_names(),
        as_of_iso="2026-09-01T00:00:00",
        top_n=10,
    )
    assert failures == 0
    assert len(fixtures) == 2
    assert [call[7] for call in stub.calls] == [
        "Playoffs: Grand Final",
        None,
    ]


def test_export_fixtures_passes_per_fixture_event_name():
    # P17b (plan#7): export_fixtures forwards each fixture's own event
    # string as event_name (not a shared value), so distinct fixtures
    # reach predict with distinct event_name values.
    stub = _StubPredictor(results=[_make_result(), _make_result()])
    specs = [
        _make_spec("1", event="VCT 2026: EMEA Stage 2"),
        _make_spec("2", event="VCT 2026: EMEA Stage 3"),
    ]
    fixtures, failures, _present = ep.export_fixtures(
        stub,
        specs,
        _team_names(),
        as_of_iso="2026-09-01T00:00:00",
        top_n=10,
    )
    assert failures == 0
    assert len(fixtures) == 2
    assert [call[6] for call in stub.calls] == [
        "VCT 2026: EMEA Stage 2",
        "VCT 2026: EMEA Stage 3",
    ]


def _two_era_config_data():
    """Return a minimal valid config dict with two eras (old/new).

    The ``old`` era runs through 2026-12-31 and the ``new`` era starts
    2027-01-01 with a different pool, so a fixture's scheduled date
    decides which pool it gets (task 134 D2).

    Returns:
        A config dict with eras ``old`` and ``new``.

    Raises:
        Nothing.
    """
    return {
        "region": "emea",
        "active_era": "new",
        "eras": [
            {
                "name": "old",
                "start": "2026-01-01",
                "end": "2027-01-01",
                "map_pool": [
                    "Abyss", "Ascent", "Haven", "Lotus", "Split",
                    "Summit", "Sunset",
                ],
            },
            {
                "name": "new",
                "start": "2027-01-01",
                "end": None,
                "map_pool": [
                    "Abyss", "Ascent", "Haven", "Lotus", "Pearl",
                    "Split", "Summit",
                ],
            },
        ],
        "event_urls": [
            (
                "https://www.vlr.gg/event/matches/2976/"
                "vct-2026-emea-stage-2/?group=completed"
            ),
        ],
    }


def test_export_fixtures_resolves_pool_from_fixture_date(tmp_path):
    # Task 134 D2: a fixture's veto pool is the era of its scheduled
    # date, not the export's as-of date. The as-of date is still in
    # the old era, yet the 2027 fixture gets the new pool.
    cfg_path = tmp_path / "config.json"
    _write_json(cfg_path, _two_era_config_data())
    tmp_cfg = load_config(cfg_path)
    as_of = "2026-12-21T12:00:00"
    assert tmp_cfg.era_as_of(datetime.fromisoformat(as_of)).name == "old"
    stub = _StubPredictor(results=[_make_result(), _make_result()])
    specs = [
        _make_spec("old", scheduled_at="2026-12-30T10:00:00"),
        _make_spec("new", scheduled_at="2027-01-11T05:00:00"),
    ]
    _fixtures, failures, _present = ep.export_fixtures(
        stub,
        specs,
        _team_names(),
        as_of_iso=as_of,
        top_n=10,
        era_config=tmp_cfg,
    )
    assert failures == 0
    assert [call[3] for call in stub.calls] == [
        [
            "Abyss", "Ascent", "Haven", "Lotus", "Split", "Summit",
            "Sunset",
        ],
        [
            "Abyss", "Ascent", "Haven", "Lotus", "Pearl", "Split",
            "Summit",
        ],
    ]


def test_export_fixtures_uncovered_fixture_date_excluded(tmp_path, caplog):
    # Task 134 D2: a fixture whose scheduled date no era covers raises
    # ConfigError inside the per-fixture try, so it is excluded and
    # counted as a failure while the covered fixture still exports.
    data = _two_era_config_data()
    data["eras"][0]["start"] = "2027-01-05"
    data["eras"][0]["end"] = "2027-02-01"
    data["eras"][1]["start"] = "2027-02-01"
    cfg_path = tmp_path / "config.json"
    _write_json(cfg_path, data)
    tmp_cfg = load_config(cfg_path)
    stub = _StubPredictor(results=[_make_result()])
    specs = [
        _make_spec("uncovered", scheduled_at="2027-01-02T10:00:00"),
        _make_spec("covered", scheduled_at="2027-01-11T05:00:00"),
    ]
    with caplog.at_level(logging.ERROR, logger=ep.logger.name):
        fixtures, failures, _present = ep.export_fixtures(
            stub,
            specs,
            _team_names(),
            as_of_iso="2026-12-21T12:00:00",
            top_n=10,
            era_config=tmp_cfg,
        )
    assert [f["match_id"] for f in fixtures] == ["covered"]
    assert failures == 1
    assert len(stub.calls) == 1
    assert "no era covers" in caplog.text


def test_export_fixtures_logs_era_counts(tmp_path, caplog):
    # Task 134 D2: after the loop one INFO line logs the fixture count
    # per era name.
    cfg_path = tmp_path / "config.json"
    _write_json(cfg_path, _two_era_config_data())
    tmp_cfg = load_config(cfg_path)
    stub = _StubPredictor(results=[_make_result(), _make_result()])
    specs = [
        _make_spec("old", scheduled_at="2026-12-30T10:00:00"),
        _make_spec("new", scheduled_at="2027-01-11T05:00:00"),
    ]
    with caplog.at_level(logging.INFO, logger=ep.logger.name):
        ep.export_fixtures(
            stub,
            specs,
            _team_names(),
            as_of_iso="2026-12-21T12:00:00",
            top_n=10,
            era_config=tmp_cfg,
        )
    assert "fixture map-pool eras: {'new': 1, 'old': 1}" in caplog.text


def test_fixture_map_pool_uses_utc_calendar_date():
    # Task 134 D2: the fixture's scheduled_at UTC calendar date decides
    # the era — 23:59:59 on Dec 31 is the old era, midnight Jan 1 the
    # new one.
    cfg = load_config()
    old_spec = _make_spec("old", scheduled_at="2026-12-31T23:59:59")
    new_spec = _make_spec("new", scheduled_at="2027-01-01T00:00:00")
    assert ep.fixture_map_pool(old_spec, cfg) == list(
        cfg.era_as_of(datetime(2026, 12, 31)).map_pool
    )
    assert ep.fixture_map_pool(new_spec, cfg) == list(
        cfg.era_as_of(datetime(2027, 1, 1)).map_pool
    )
    assert "Sunset" in ep.fixture_map_pool(old_spec, cfg)
    assert "Pearl" in ep.fixture_map_pool(new_spec, cfg)


def test_main_non_stage_event_excluded_others_export(tmp_path, monkeypatch):
    # P17b (D6 through D14): a fixture whose event has no parseable
    # "Stage N" token raises the event_stage ValueError out of
    # predict(); the D13 per-fixture policy excludes it (logged) while
    # the Stage fixture still exports, and one failure of two stays at
    # the D14 threshold (0.5 is not > 0.5, so nothing aborts).
    stub = _NonStageRaisingPredictor(results=[_make_result()])
    records = [
        {
            "match_id": "1",
            "event": "VCT 2026: EMEA Stage 2",
            "scheduled_at": "2026-09-13T10:00:00",
            "best_of": "Bo3",
            "team_a_id": "A",
            "team_b_id": "B",
        },
        {
            "match_id": "2",
            "event": "VCT Masters Tokyo",
            "scheduled_at": "2026-09-13T11:00:00",
            "best_of": "Bo3",
            "team_a_id": "A",
            "team_b_id": "B",
        },
    ]
    _run_export_main(
        tmp_path,
        monkeypatch,
        records,
        ["--as-of-date", "2026-09-01T00:00:00"],
        stub,
    )
    # The non-Stage fixture raises inside predict (before the stub
    # records the call), so only the successful Stage fixture is
    # recorded; the other is excluded and never exported.
    assert len(stub.calls) == 1
    assert stub.calls[0][6] == "VCT 2026: EMEA Stage 2"
    artifact_path = tmp_path / "v1" / "predictions.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    contract.validate_artifact(artifact)
    assert len(artifact["fixtures"]) == 1
    assert artifact["fixtures"][0]["match_id"] == "1"


# --------------------------------------------------------------------------
# intervals_present (D12)
# --------------------------------------------------------------------------


def test_intervals_present_true_when_any_non_null():
    # A non-null interval_low on any fixture makes the OR True.
    pm = _make_per_map(
        (0.5, 0.1, 0.1, 0.3),
        interval_low=(0.3, 0.0, 0.0, 0.2),
        interval_high=(0.7, 0.3, 0.3, 0.5),
    )
    stub = _StubPredictor(results=[_make_result(per_map=(pm,))])
    _fixtures, failures, present = ep.export_fixtures(
        stub,
        [_make_spec("1")],
        _team_names(),
        as_of_iso="2026-09-01T00:00:00",
        top_n=10,
    )
    assert failures == 0
    assert present is True


def test_intervals_present_false_when_all_null():
    # Every stub interval null -> False.
    pm = _make_per_map((0.5, 0.1, 0.1, 0.3))
    stub = _StubPredictor(results=[_make_result(per_map=(pm,))])
    _fixtures, failures, present = ep.export_fixtures(
        stub,
        [_make_spec("1")],
        _team_names(),
        as_of_iso="2026-09-01T00:00:00",
        top_n=10,
    )
    assert failures == 0
    assert present is False


def test_intervals_present_false_for_empty_list():
    # Zero exported fixtures -> False.
    stub = _StubPredictor(results=[_make_result()])
    fixtures, failures, present = ep.export_fixtures(
        stub,
        [],
        _team_names(),
        as_of_iso="2026-09-01T00:00:00",
        top_n=10,
    )
    assert fixtures == []
    assert failures == 0
    assert present is False


# --------------------------------------------------------------------------
# Failure policy (D13/D14)
# --------------------------------------------------------------------------


def test_export_fixtures_excludes_unknown_team_and_logs(caplog):
    # D7: a team missing from the name map is excluded with an ERROR
    # log naming the id, the sibling is exported.
    stub = _StubPredictor(results=[_make_result()])
    specs = [
        _make_spec("1"),
        _make_spec("2", team_b_id="MISSING"),
    ]
    with caplog.at_level(logging.ERROR):
        fixtures, failures, _present = ep.export_fixtures(
            stub,
            specs,
            _team_names(),
            as_of_iso="2026-09-01T00:00:00",
            top_n=10,
        )
    assert [fixture["match_id"] for fixture in fixtures] == ["1"]
    assert failures == 1
    assert len(stub.calls) == 1
    assert any("MISSING" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    "error_type",
    [ValueError, KeyError, ep.ConfigError],
    ids=["ValueError", "KeyError", "ConfigError"],
)
def test_export_fixtures_predict_per_fixture_error_excluded(error_type):
    # Each PER_FIXTURE_ERRORS member out of predict is excluded and
    # counted (D13).
    stub = _StubPredictor(
        results=[_make_result()], error=error_type("boom")
    )
    fixtures, failures, _present = ep.export_fixtures(
        stub,
        [_make_spec("1")],
        _team_names(),
        as_of_iso="2026-09-01T00:00:00",
        top_n=10,
    )
    assert fixtures == []
    assert failures == 1


def test_export_fixtures_typeerror_propagates():
    # TypeError is never swallowed (D13).
    stub = _StubPredictor(results=[_make_result()], error=TypeError("boom"))
    with pytest.raises(TypeError, match="boom"):
        ep.export_fixtures(
            stub,
            [_make_spec("1")],
            _team_names(),
            as_of_iso="2026-09-01T00:00:00",
            top_n=10,
        )


def test_main_abort_writes_nothing_and_keeps_existing(tmp_path, monkeypatch):
    # D14: with --max-failure-fraction 0.0 and one of two fixtures
    # failing, ExportAbortedError is raised and nothing is written; a
    # pre-existing artifact's bytes stay unchanged.
    stub = _StubPredictor(results=[_make_result(), _make_result()])
    records = [_good_record("1"), _good_record("2")]
    # Make the second record fail pre-flight: team_b_id not in the name
    # map.
    records[1]["team_b_id"] = "MISSING"
    argv = [
        "--as-of-date", "2026-09-01T00:00:00",
        "--max-failure-fraction", "0.0",
    ]
    with pytest.raises(ep.ExportAbortedError):
        _run_export_main(tmp_path, monkeypatch, records, argv, stub)
    artifact_path = tmp_path / "v1" / "predictions.json"
    # The first run raised inside _run_export_main, so nothing was
    # written.
    assert not artifact_path.exists()

    # Pre-existing artifact is preserved on a second aborted run.
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_bytes(b"previous bytes\n")
    with pytest.raises(ep.ExportAbortedError):
        _run_export_main(tmp_path, monkeypatch, records, argv, stub)
    assert artifact_path.read_bytes() == b"previous bytes\n"
    assert list((tmp_path / "v1").glob("*.tmp")) == []


def test_main_invalid_records_count_toward_failure_fraction(
    tmp_path, monkeypatch
):
    # D14: invalid records (D2/D3 violations) count toward the failure
    # fraction. One valid + two invalid records = 3 attempted, 2
    # failed, 2/3 > 0.5, so the run aborts and writes nothing.
    stub = _StubPredictor(results=[_make_result()])
    records = [
        _good_record("1"),
        # Missing team_a_id -> invalid (D2).
        {
            "match_id": "2",
            "event": "E",
            "scheduled_at": "2026-09-13T10:00:00",
            "best_of": "Bo3",
            "team_b_id": "B",
        },
        # Unknown best_of -> invalid (D3).
        {
            "match_id": "3",
            "event": "E",
            "scheduled_at": "2026-09-13T10:00:00",
            "best_of": "Bo7",
            "team_a_id": "A",
            "team_b_id": "B",
        },
    ]
    argv = [
        "--as-of-date", "2026-09-01T00:00:00",
        "--max-failure-fraction", "0.5",
    ]
    with pytest.raises(ep.ExportAbortedError):
        _run_export_main(tmp_path, monkeypatch, records, argv, stub)
    assert not (tmp_path / "v1" / "predictions.json").exists()


def test_main_all_past_fixtures_writes_empty_artifact(tmp_path, monkeypatch):
    # D14/D9: an all-past list writes a valid artifacts with fixtures
    # == [] and does not abort.
    stub = _StubPredictor(results=[_make_result()])
    record = _good_record("past")
    record["scheduled_at"] = "2026-09-01T10:00:00"
    _run_export_main(
        tmp_path,
        monkeypatch,
        [record],
        ["--as-of-date", "2026-09-13T00:00:00"],
        stub,
    )
    assert len(stub.calls) == 0
    artifact_path = tmp_path / "v1" / "predictions.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    contract.validate_artifact(artifact)
    assert artifact["fixtures"] == []


def test_main_constructor_valueerror_propagates(tmp_path, monkeypatch):
    # D13's fatal path: a Predictor constructor ValueError propagates
    # and writes nothing.
    monkeypatch.setattr(ep.evaluate, "load_matches_table",
                        partial(_load_matches_table_stub, _stub_matches_df()))
    monkeypatch.setattr(ep.predict, "Predictor", _RaisingCtor)
    fixtures_path = tmp_path / "fixtures.json"
    _write_json(fixtures_path, {"fixtures": [_good_record("1")]})
    with pytest.raises(ValueError, match="staleness"):
        ep.main(
            [
                "--output-dir", str(tmp_path),
                "--version", "v1",
                "--tracked-events",
                str(tmp_path / "no_such_tracked_events.json"),
                "--fixtures", str(fixtures_path),
                "--as-of-date", "2026-09-01T00:00:00",
                "--branding-overrides",
                str(tmp_path / "no_such_overrides.json"),
                "--logo-root",
                str(tmp_path / "no_such_logo_root"),
            ]
        )
    assert not (tmp_path / "v1" / "predictions.json").exists()


def test_main_invalid_failure_fraction_raises_before_io(tmp_path):
    # D14: --max-failure-fraction outside [0, 1] raises before any I/O
    # (no fixtures file needed).
    with pytest.raises(ValueError, match="max-failure-fraction"):
        ep.main(
            [
                "--output-dir", str(tmp_path),
                "--version", "v1",
                "--tracked-events",
                str(tmp_path / "no_such_tracked_events.json"),
                "--max-failure-fraction", "1.5",
                "--branding-overrides",
                str(tmp_path / "no_such_overrides.json"),
                "--logo-root",
                str(tmp_path / "no_such_logo_root"),
            ]
        )


def test_main_rejects_tz_aware_as_of_date(tmp_path):
    # A5/D8: a timezone-aware --as-of-date raises before any I/O.
    with pytest.raises(ValueError, match="timezone-aware"):
        ep.main(
            [
                "--output-dir", str(tmp_path),
                "--version", "v1",
                "--tracked-events",
                str(tmp_path / "no_such_tracked_events.json"),
                "--as-of-date", "2026-09-13T10:00:00+00:00",
                "--branding-overrides",
                str(tmp_path / "no_such_overrides.json"),
                "--logo-root",
                str(tmp_path / "no_such_logo_root"),
            ]
        )


# --------------------------------------------------------------------------
# Atomic write (D15)
# --------------------------------------------------------------------------


def test_write_artifact_leaves_no_temp_files(tmp_path):
    # After a successful run no *.tmp file remains in the output dir.
    path = tmp_path / "v1" / "predictions.json"
    ep.write_artifact(_make_test_artifact(), path)
    assert path.exists()
    assert list((tmp_path / "v1").glob("*.tmp")) == []
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_artifact_validate_raise_keeps_existing(tmp_path, monkeypatch):
    # When validate_artifact raises, the pre-existing artifact is
    # byte-identical and no temp file remains (D15's invariant).
    path = tmp_path / "v1" / "predictions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"previous bytes\n")

    monkeypatch.setattr(
        ep.contract, "validate_artifact", _raising_validate_artifact
    )
    with pytest.raises(ValidationError, match="boom"):
        ep.write_artifact(_make_test_artifact(), path)
    assert path.read_bytes() == b"previous bytes\n"
    assert list((tmp_path / "v1").glob("*.tmp")) == []


def test_write_artifact_replace_raise_cleans_temp(tmp_path, monkeypatch):
    # When the final os.replace raises, the finally removes the temp
    # file and the pre-existing artifact is untouched.
    path = tmp_path / "v1" / "predictions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"previous bytes\n")

    monkeypatch.setattr(ep.os, "replace", _raising_replace)
    with pytest.raises(OSError, match="replace failed"):
        ep.write_artifact(_make_test_artifact(), path)
    assert path.read_bytes() == b"previous bytes\n"
    assert list((tmp_path / "v1").glob("*.tmp")) == []


# --------------------------------------------------------------------------
# Provenance (D17/D18)
# --------------------------------------------------------------------------


def test_write_and_read_model_provenance_round_trip(tmp_path):
    # write_model_provenance writes exactly the three keys and
    # read_model_version returns the sha.
    path = model_provenance.write_model_provenance(
        tmp_path,
        "v1",
        git_sha="abc1234",
        trained_at="2026-09-13T10:00:00",
        drivers=["train_ordinal_logit.py", "train_temperature_scaling.py"],
    )
    assert path == tmp_path / "v1" / "model_provenance.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"git_sha", "trained_at", "drivers"}
    assert data["git_sha"] == "abc1234"
    assert data["trained_at"] == "2026-09-13T10:00:00"
    assert data["drivers"] == [
        "train_ordinal_logit.py",
        "train_temperature_scaling.py",
    ]
    assert model_provenance.read_model_version(tmp_path, "v1") == "abc1234"


def test_write_model_provenance_rejects_bad_arguments(tmp_path):
    # git_sha must be non-empty; drivers a non-empty sequence of
    # non-empty strings.
    with pytest.raises(ValueError, match="git_sha"):
        model_provenance.write_model_provenance(
            tmp_path, "v1", git_sha="", trained_at="2026-09-13T10:00:00",
            drivers=["a.py"],
        )
    with pytest.raises(ValueError, match="drivers"):
        model_provenance.write_model_provenance(
            tmp_path, "v1", git_sha="abc", trained_at="2026-09-13T10:00:00",
            drivers=[],
        )
    with pytest.raises(ValueError, match="driver"):
        model_provenance.write_model_provenance(
            tmp_path, "v1", git_sha="abc", trained_at="2026-09-13T10:00:00",
            drivers=["a.py", 5],
        )


def test_read_model_version_missing_returns_unstamped(tmp_path, caplog):
    # A missing sidecar soft-paths to "unstamped" and logs at WARNING.
    with caplog.at_level(logging.WARNING):
        version = model_provenance.read_model_version(tmp_path, "v1")
    assert version == model_provenance.UNSTAMPED_MODEL_VERSION
    assert any(record.levelno == logging.WARNING for record in caplog.records)
    assert any("python -m drivers.model_provenance" in record.message
               for record in caplog.records)


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        json.dumps({"trained_at": "x", "drivers": ["a.py"]}),
        json.dumps({"git_sha": "   ", "trained_at": "x", "drivers": ["a.py"]}),
        json.dumps({"git_sha": 123, "trained_at": "x", "drivers": ["a.py"]}),
    ],
)
def test_read_model_version_malformed_sidecar_soft(tmp_path, caplog, content):
    # Every unusable sidecar takes the same soft path without raising.
    path = tmp_path / "v1" / "model_provenance.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert model_provenance.read_model_version(tmp_path, "v1") == (
            model_provenance.UNSTAMPED_MODEL_VERSION
        )
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_export_main_model_version_unstamped_and_sha(tmp_path, monkeypatch):
    # main() puts "unstamped" into model_version when no sidecar exists,
    # and the sha when one does.
    stub = _StubPredictor(results=[_make_result()])
    records = [_good_record("1")]
    argv = ["--as-of-date", "2026-09-01T00:00:00"]

    _run_export_main(tmp_path, monkeypatch, records, argv, stub)
    artifact_path = tmp_path / "v1" / "predictions.json"
    unstamped = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert (
        unstamped["model_version"] == model_provenance.UNSTAMPED_MODEL_VERSION
    )

    model_provenance.write_model_provenance(
        tmp_path, "v1", git_sha="deadbeef",
        trained_at="2026-09-13T10:00:00", drivers=["a.py"],
    )
    stub2 = _StubPredictor(results=[_make_result()])
    _run_export_main(tmp_path, monkeypatch, records, argv, stub2)
    stamped = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert stamped["model_version"] == "deadbeef"


def test_model_provenance_parse_args_overrides():
    # The stamping CLI honours --git-sha/--trained-at/--drivers.
    args = model_provenance.parse_args(
        [
            "--version", "v2",
            "--output-dir", "/tmp/x",
            "--git-sha", "abc",
            "--trained-at", "2026-09-13T10:00:00",
            "--drivers", "a.py,b.py",
        ]
    )
    assert args.version == "v2"
    assert args.output_dir == "/tmp/x"
    assert args.git_sha == "abc"
    assert args.trained_at == "2026-09-13T10:00:00"
    assert args.drivers == "a.py,b.py"


def test_model_provenance_main_honours_overrides(tmp_path):
    # The stamping CLI writes the overridden three values.
    rc = model_provenance.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--git-sha", "deadbeef",
            "--trained-at", "2026-09-13T10:00:00",
            "--drivers", "a.py,b.py",
        ]
    )
    assert rc == 0
    data = json.loads(
        (tmp_path / "v1" / "model_provenance.json").read_text(encoding="utf-8")
    )
    assert data["git_sha"] == "deadbeef"
    assert data["trained_at"] == "2026-09-13T10:00:00"
    assert data["drivers"] == ["a.py", "b.py"]


def test_model_provenance_main_rejects_tz_aware_trained_at(tmp_path):
    # A timezone-aware --trained-at raises before writing.
    with pytest.raises(ValueError, match="timezone-aware"):
        model_provenance.main(
            [
                "--output-dir", str(tmp_path),
                "--version", "v1",
                "--git-sha", "abc",
                "--trained-at", "2026-09-13T10:00:00+00:00",
            ]
        )
    assert not (tmp_path / "v1" / "model_provenance.json").exists()


# --------------------------------------------------------------------------
# Team identity branding pass (P39b/D38)
# --------------------------------------------------------------------------


def test_main_branding_missing_file_warns_and_neutralises(
    tmp_path, monkeypatch, caplog
):
    # No team_branding.json: export succeeds with a WARNING, every team
    # ships null tag/logo and the neutral colours (A base, B rule-4).
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1")],
        ["--as-of-date", "2026-09-01T00:00:00"],
        stub,
    )
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    fixture = artifact["fixtures"][0]
    assert fixture["team_a"]["tag"] is None
    assert fixture["team_a"]["logo"] is None
    assert fixture["team_a"]["color"] == {
        "light": "#7a7a7a",
        "dark": "#7a7a7a",
    }
    assert fixture["team_b"]["tag"] is None
    assert fixture["team_b"]["logo"] is None
    assert fixture["team_b"]["color"] == {
        "light": "#2e2e2e",
        "dark": "#d4d4d4",
    }
    assert "teams ship tag/logo null and neutral colours" in caplog.text


def test_main_branding_malformed_file_warns_and_succeeds(
    tmp_path, monkeypatch, caplog
):
    # Malformed team_branding.json: export succeeds with a WARNING.
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / "team_branding.json").write_text(
        "{not json", encoding="utf-8"
    )
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1")],
        ["--as-of-date", "2026-09-01T00:00:00"],
        stub,
    )
    artifact = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(artifact) is None
    assert artifact["fixtures"][0]["team_a"]["color"] is not None
    assert "team branding file" in caplog.text
    assert "not valid JSON" in caplog.text


def test_main_branding_malformed_overrides_warns_and_succeeds(
    tmp_path, monkeypatch, caplog
):
    # Malformed overrides file: export succeeds with a WARNING naming it.
    overrides = tmp_path / "bad_overrides.json"
    overrides.write_text("{not json", encoding="utf-8")
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1")],
        [
            "--as-of-date", "2026-09-01T00:00:00",
            "--branding-overrides", str(overrides),
        ],
        stub,
    )
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(artifact) is None
    assert "team branding overrides file" in caplog.text


def test_main_branding_team_absent_from_branding_doc(
    tmp_path, monkeypatch
):
    # A team in a fixture absent from team_branding.json gets null
    # tag/logo and a neutral colour; the documented team is branded.
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        version_dir / "team_branding.json",
        {
            "schema_version": 1,
            "teams": {
                "A": {
                    "status": "ok",
                    "tag": "TA",
                    "primary": "#ce0037",
                    "secondary": None,
                }
            },
        },
    )
    stub = _StubPredictor(results=[_make_result()])
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1")],
        ["--as-of-date", "2026-09-01T00:00:00"],
        stub,
    )
    artifact = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    fixture = artifact["fixtures"][0]
    assert fixture["team_a"]["tag"] == "TA"
    assert fixture["team_a"]["color"] is not None
    assert fixture["team_b"]["tag"] is None
    assert fixture["team_b"]["logo"] is None
    assert fixture["team_b"]["color"] == {
        "light": "#7a7a7a",
        "dark": "#7a7a7a",
    }


def test_main_branding_digit_team_logo_from_tmp_root(
    tmp_path, monkeypatch
):
    # Digit-id teams with an existing PNG under --logo-root get the
    # /logos/<id>.png path; teams absent from branding stay null.
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        version_dir / "team_branding.json",
        {
            "schema_version": 1,
            "teams": {
                "123": {
                    "status": "ok",
                    "tag": "ONE",
                    "logo_path": "logos/123.png",
                    "primary": "#1e64ff",
                    "secondary": None,
                }
            },
        },
    )
    logo_root = tmp_path / "public"
    logos = logo_root / "logos"
    logos.mkdir(parents=True)
    (logos / "123.png").write_bytes(b"png")
    matches_df = _export_matches_df(
        [
            {"match_id": "0"},
            {
                "match_id": "5",
                "team1_id": "123",
                "team1_name": "Team One",
                "team2_id": "124",
                "team2_name": "Team Two",
            },
        ]
    )
    record = {
        "match_id": "1",
        "event": "Example Event",
        "scheduled_at": "2026-09-13T10:00:00",
        "best_of": "Bo3",
        "team_a_id": "123",
        "team_b_id": "124",
    }
    stub = _StubPredictor(results=[_make_result()])
    _run_export_main(
        tmp_path,
        monkeypatch,
        [record],
        [
            "--as-of-date", "2026-09-01T00:00:00",
            "--logo-root", str(logo_root),
        ],
        stub,
        matches_df=matches_df,
    )
    artifact = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    fixture = artifact["fixtures"][0]
    assert fixture["team_a"]["logo"] == "/logos/123.png"
    assert fixture["team_b"]["logo"] is None
    assert fixture["team_b"]["tag"] is None


def test_main_branding_results_records_are_branded(tmp_path, monkeypatch):
    # Results records are branded by the same pass as fixtures.
    _write_test_archive(
        tmp_path,
        match_ids=("777",),
        matches=[
            _archive_frame_row(
                "777",
                team1_id="123",
                team1_name="Team One",
                team2_id="124",
                team2_name="Team Two",
            )
        ],
    )
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        version_dir / "team_branding.json",
        {
            "schema_version": 1,
            "teams": {
                "123": {
                    "status": "ok",
                    "tag": "ONE",
                    "primary": "#ce0037",
                    "secondary": None,
                },
                "124": {
                    "status": "ok",
                    "tag": "TWO",
                    "primary": "#1e64ff",
                    "secondary": None,
                },
            },
        },
    )
    stub = _StubPredictor(results=[_make_result()])
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1")],
        ["--as-of-date", "2026-09-01T00:00:00"],
        stub,
    )
    artifact = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    record = artifact["results"][0]
    assert record["match_id"] == "777"
    assert record["team_a"]["tag"] == "ONE"
    assert record["team_a"]["color"] is not None
    assert record["team_b"]["tag"] == "TWO"
    assert record["team_b"]["color"] is not None


# --------------------------------------------------------------------------
# Real-v1 smoke test (slow + skip-guarded)
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_v1_smoke_available(),
    reason="materialised v1 tables + the four fitted *_model.json "
    "artifacts not present (run materialize.py and the training "
    "drivers first)",
)
def test_real_v1_export_smoke(tmp_path):
    # The only test binding the schema to the shipped dataclasses: copy
    # the three tables, the four model artifacts and (when present) the
    # replicates + sidecar into tmp_path/v1, then run the real export
    # with reduced knobs. The team pair is DELIBERATELY repeated across
    # the two records: predict() resolves event_stage by an exact
    # (team_a, team_b, as_of) matches-row lookup (finding 1), so only
    # fixtures matching the as-of row can be predicted — a second,
    # different pair would fail and abort the run. The assertions below
    # therefore pin that the two exported records differ only in their
    # identity keys (match_id/event/scheduled_at).
    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    for table in (
        "matches",
        "maps",
        "labels",
        "splits",
        "player_map_stats",
        "team_identities",
    ):
        shutil.copy2(
            Path(f"data/v1/{table}.parquet"), v1_dir / f"{table}.parquet"
        )
    for model in (
        "ordinal_logit_model",
        "temperature_scaling_model",
        "conditional_logit_ban_model",
        "conditional_logit_pick_model",
    ):
        shutil.copy2(Path(f"data/v1/{model}.json"), v1_dir / f"{model}.json")
    for optional in ("ordinal_bootstrap_replicates.json",
                     "model_provenance.json"):
        source = Path(f"data/v1/{optional}")
        if source.exists():
            shutil.copy2(source, v1_dir / optional)

    matches = pd.read_parquet(v1_dir / "matches.parquet")
    completed = matches[matches["status"] == "completed"].sort_values("date")
    row = completed.iloc[-1]
    team_a = str(row["team1_id"])
    team_b = str(row["team2_id"])
    as_of_date = str(row["date"])
    records = [
        {
            "match_id": "999901",
            "event": "Smoke Event 1",
            "scheduled_at": "2026-09-13T10:00:00",
            "best_of": "Bo3",
            "team_a_id": team_a,
            "team_b_id": team_b,
        },
        {
            "match_id": "999902",
            "event": "Smoke Event 2",
            "scheduled_at": "2026-09-14T10:00:00",
            "best_of": "Bo3",
            "team_a_id": team_a,
            "team_b_id": team_b,
        },
    ]
    fixtures_path = tmp_path / "fixtures.json"
    _write_json(fixtures_path, {"fixtures": records})

    rc = ep.main(
        [
            "--output-dir", str(tmp_path),
            "--version", "v1",
            "--tracked-events",
            str(tmp_path / "no_such_tracked_events.json"),
            "--fixtures", str(fixtures_path),
            "--as-of-date", as_of_date,
            "--top-n", "1",
            "--n-samples", "2",
            "--branding-overrides",
            str(tmp_path / "no_such_overrides.json"),
            "--logo-root",
            str(tmp_path / "no_such_logo_root"),
        ]
    )
    assert rc == 0
    artifact_path = tmp_path / "v1" / "predictions.json"
    assert artifact_path.exists()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    contract.validate_artifact(artifact)
    assert json.loads(json.dumps(artifact)) == artifact
    fixtures = artifact["fixtures"]
    assert len(fixtures) == 2
    first, second = fixtures
    assert first["match_id"] == "999901"
    assert second["match_id"] == "999902"
    assert first["event"] == "Smoke Event 1"
    assert second["event"] == "Smoke Event 2"
    assert first["scheduled_at"] == "2026-09-13T10:00:00"
    assert second["scheduled_at"] == "2026-09-14T10:00:00"
    # The two records are otherwise identical — the same team pair was
    # predicted twice (see the comment above; finding 1).
    identity_keys = {"match_id", "event", "event_key", "scheduled_at"}
    assert {k: v for k, v in first.items() if k not in identity_keys} == {
        k: v for k, v in second.items() if k not in identity_keys
    }
    assert artifact["model_version"]


# --------------------------------------------------------------------------
# P33 results export
# --------------------------------------------------------------------------


def _export_matches_df(rows):
    """Build a matches DataFrame with every column the export reads.

    Args:
        rows: A list of partial row dicts overriding the defaults.

    Returns:
        A ``pandas.DataFrame`` with one row per input dict, each
        carrying the default columns (stub event/team names) updated by
        the row's keys.

    Raises:
        Nothing.
    """
    defaults = {
        "match_id": "0",
        "event_name": "Stub Event",
        "status": "completed",
        "date": "2026-01-01",
        "team1_id": "A",
        "team1_name": "Team A",
        "team2_id": "B",
        "team2_name": "Team B",
        "team1_score": 2,
        "team2_score": 0,
        "best_of": "Bo3",
    }
    records = []
    for row in rows:
        record = dict(defaults)
        record.update(row)
        records.append(record)
    return pd.DataFrame(records)


def _patch_empty_result_tables(monkeypatch):
    """Stub the maps and veto table loaders to empty frames.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        Nothing.
    """
    monkeypatch.setattr(
        ep.evaluate,
        "load_maps_table",
        lambda output_dir, version: pd.DataFrame(
            columns=[
                "match_id",
                "map_index",
                "map_name",
                "team1_score",
                "team2_score",
            ]
        ),
    )
    monkeypatch.setattr(
        ep.evaluate,
        "load_veto_actions_table",
        lambda output_dir, version: pd.DataFrame(
            columns=[
                "match_id",
                "step_index",
                "team",
                "action",
                "map_name",
            ]
        ),
    )


def test_export_results_empty_when_nothing_in_scope_skips_table_loads(
    tmp_path, monkeypatch
):
    # No in-scope ids -> no maps/veto table load and zero counts.
    def boom(*args, **kwargs):
        """Fail if the lazy result table loaders are called.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Ignored keyword arguments.

        Returns:
            Nothing; never returns normally.

        Raises:
            AssertionError: Always, naming the forbidden loader call.
        """
        raise AssertionError("result table loader must not be called")

    monkeypatch.setattr(ep.evaluate, "load_maps_table", boom)
    monkeypatch.setattr(ep.evaluate, "load_veto_actions_table", boom)
    monkeypatch.setattr(
        ep.results,
        "load_results_scope",
        lambda: ("Scoped Event",),
    )
    matches_df = _export_matches_df(
        [{"match_id": "m1", "event_name": "Other Event"}]
    )
    records, counts = ep.export_results(
        matches_df,
        _team_names(),
        output_dir=tmp_path,
        version="v1",
    )
    assert records == []
    assert counts == {
        "results": 0,
        "results_no_forecast": 0,
        "results_failed": 0,
    }


def test_export_results_invalid_forecast_degrades_to_forecast_invalid(
    tmp_path, monkeypatch, caplog
):
    # A schema-invalid frozen fixture (hash consistent) degrades to a
    # no-forecast record with reason forecast_invalid, not a failure.
    version_dir = tmp_path / "v1"
    version_dir.mkdir()
    fixture = ep.build_fixture(
        _make_result(),
        _make_spec(
            "9101",
            event="Scoped Event",
            scheduled_at="2026-09-10T11:00:00",
        ),
        _team_names(),
    )
    fixture["narrative"] = None
    artifact = {
        "generated_at": "2026-09-09T00:00:00",
        "model_version": "model-x",
        "dataset_version": "v1",
    }
    entry = forecast_log.build_entry(artifact, fixture)
    (version_dir / "forecast_log.jsonl").write_text(
        json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    _patch_empty_result_tables(monkeypatch)
    matches_df = _export_matches_df(
        [
            {
                "match_id": "9101",
                "event_name": "Scoped Event",
                "date": "2026-09-10T11:00:00",
                "scheduled_at_iso": "2026-09-10T11:00:00",
            }
        ]
    )
    caplog.set_level(logging.WARNING)
    records, counts = ep.export_results(
        matches_df,
        _team_names(),
        output_dir=tmp_path,
        version="v1",
    )
    assert len(records) == 1
    assert counts == {
        "results": 1,
        "results_no_forecast": 1,
        "results_failed": 0,
    }
    record = records[0]
    assert record["forecast"] is None
    assert record["comparison"] is None
    assert record["no_forecast_reason"] == "forecast_invalid"
    assert contract.validate_completed_fixture(record) is None
    assert "9101" in caplog.text


def test_export_results_missing_key_frozen_fixture_degrades(
    tmp_path, monkeypatch, caplog
):
    # A frozen fixture missing a prediction key (KeyError while
    # building the forecast block) degrades to forecast_invalid and
    # keeps the completed result with results_failed == 0.
    version_dir = tmp_path / "v1"
    version_dir.mkdir()
    fixture = ep.build_fixture(
        _make_result(),
        _make_spec(
            "9101",
            event="Scoped Event",
            scheduled_at="2026-09-10T11:00:00",
        ),
        _team_names(),
    )
    del fixture["narrative"]
    artifact = {
        "generated_at": "2026-09-09T00:00:00",
        "model_version": "model-x",
        "dataset_version": "v1",
    }
    entry = forecast_log.build_entry(artifact, fixture)
    (version_dir / "forecast_log.jsonl").write_text(
        json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    _patch_empty_result_tables(monkeypatch)
    matches_df = _export_matches_df(
        [
            {
                "match_id": "9101",
                "event_name": "Scoped Event",
                "date": "2026-09-10T11:00:00",
                "scheduled_at_iso": "2026-09-10T11:00:00",
            }
        ]
    )
    caplog.set_level(logging.WARNING)
    records, counts = ep.export_results(
        matches_df,
        _team_names(),
        output_dir=tmp_path,
        version="v1",
    )
    assert len(records) == 1
    assert counts == {
        "results": 1,
        "results_no_forecast": 1,
        "results_failed": 0,
    }
    record = records[0]
    assert record["forecast"] is None
    assert record["comparison"] is None
    assert record["no_forecast_reason"] == "forecast_invalid"
    assert contract.validate_completed_fixture(record) is None
    assert "9101" in caplog.text


def test_export_results_null_p_a_wins_map_degrades(
    tmp_path, monkeypatch, caplog
):
    # A null p_a_wins_map on a played map used to raise TypeError in
    # compare and abort the export; it now degrades to forecast_invalid
    # with results_failed == 0.
    version_dir = tmp_path / "v1"
    version_dir.mkdir()
    result = _make_result(
        per_map=(_make_per_map((0.6, 0.1, 0.1, 0.2)),)
    )
    fixture = ep.build_fixture(
        result,
        _make_spec(
            "9101",
            event="Scoped Event",
            scheduled_at="2026-09-10T11:00:00",
        ),
        _team_names(),
    )
    fixture["overall"]["per_map"][0]["p_a_wins_map"] = None
    artifact = {
        "generated_at": "2026-09-09T00:00:00",
        "model_version": "model-x",
        "dataset_version": "v1",
    }
    entry = forecast_log.build_entry(artifact, fixture)
    (version_dir / "forecast_log.jsonl").write_text(
        json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    monkeypatch.setattr(
        ep.evaluate,
        "load_maps_table",
        lambda output_dir, version: pd.DataFrame(
            [
                {
                    "match_id": "9101",
                    "map_index": 0,
                    "map_name": "Ascent",
                    "team1_score": 13,
                    "team2_score": 5,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        ep.evaluate,
        "load_veto_actions_table",
        lambda output_dir, version: pd.DataFrame(
            columns=[
                "match_id",
                "step_index",
                "team",
                "action",
                "map_name",
            ]
        ),
    )
    matches_df = _export_matches_df(
        [
            {
                "match_id": "9101",
                "event_name": "Scoped Event",
                "date": "2026-09-10T11:00:00",
                "scheduled_at_iso": "2026-09-10T11:00:00",
            }
        ]
    )
    caplog.set_level(logging.WARNING)
    records, counts = ep.export_results(
        matches_df,
        _team_names(),
        output_dir=tmp_path,
        version="v1",
    )
    assert len(records) == 1
    assert counts == {
        "results": 1,
        "results_no_forecast": 1,
        "results_failed": 0,
    }
    record = records[0]
    assert record["forecast"] is None
    assert record["comparison"] is None
    assert record["no_forecast_reason"] == "forecast_invalid"
    assert record["result"]["maps"][0]["map_name"] == "Ascent"
    assert contract.validate_completed_fixture(record) is None
    assert "9101" in caplog.text


def test_export_results_corrupt_result_row_excluded_and_counted(
    tmp_path, monkeypatch, caplog
):
    # An unknown best_of is corrupt result data: that row is excluded
    # and counted results_failed while the other row is kept.
    monkeypatch.setattr(
        ep.results,
        "load_results_scope",
        lambda: ("Scoped Event",),
    )
    _patch_empty_result_tables(monkeypatch)
    matches_df = _export_matches_df(
        [
            {
                "match_id": "m_bad",
                "event_name": "Scoped Event",
                "date": "2026-09-05T11:00:00",
                "best_of": "Bo7",
            },
            {
                "match_id": "m_good",
                "event_name": "Scoped Event",
                "date": "2026-09-06T11:00:00",
                "best_of": "Bo3",
            },
        ]
    )
    caplog.set_level(logging.ERROR)
    records, counts = ep.export_results(
        matches_df,
        _team_names(),
        output_dir=tmp_path,
        version="v1",
    )
    assert [r["match_id"] for r in records] == ["m_good"]
    assert counts == {
        "results": 1,
        "results_no_forecast": 1,
        "results_failed": 1,
    }
    assert "m_bad" in caplog.text


def test_main_drops_upcoming_spec_already_completed(
    tmp_path, monkeypatch, caplog
):
    # D15: an upcoming spec whose match_id is already completed is
    # dropped with one INFO line and never predicted.
    monkeypatch.setattr(
        ep.results,
        "load_results_scope",
        lambda: ("Scoped Event",),
    )
    _patch_empty_result_tables(monkeypatch)
    matches_df = _export_matches_df(
        [
            {"match_id": "0"},
            {
                "match_id": "1",
                "event_name": "Scoped Event",
                "date": "2026-09-05T11:00:00",
                "team1_score": 2,
                "team2_score": 1,
            },
        ]
    )
    stub = _StubPredictor(results=[])
    caplog.set_level(logging.INFO)
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1")],
        ["--as-of-date", "2026-09-01T00:00:00"],
        stub,
        matches_df=matches_df,
    )
    assert stub.calls == []
    assert "dropped 1 upcoming fixture(s) already completed" in caplog.text
    artifact_path = tmp_path / "v1" / "predictions.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["fixtures"] == []
    assert [r["match_id"] for r in artifact["results"]] == ["1"]


def test_main_summary_line_has_results_counts(
    tmp_path, monkeypatch, caplog
):
    # The summary line ends with the three results counts.
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.INFO)
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1")],
        ["--as-of-date", "2026-09-01T00:00:00"],
        stub,
    )
    assert (
        "results=0 results_no_forecast=0 results_failed=0"
        in caplog.text
    )


def test_main_malformed_forecast_log_is_fatal(tmp_path, monkeypatch):
    # A malformed forecast log is fatal via read_log and writes nothing.
    version_dir = tmp_path / "v1"
    version_dir.mkdir()
    (version_dir / "forecast_log.jsonl").write_text(
        "not json\n", encoding="utf-8"
    )
    stub = _StubPredictor(results=[_make_result()])
    with pytest.raises(ValueError, match="forecast log line 1"):
        _run_export_main(
            tmp_path,
            monkeypatch,
            [_good_record("1")],
            ["--as-of-date", "2026-09-01T00:00:00"],
            stub,
        )
    assert not (version_dir / "predictions.json").exists()


# --------------------------------------------------------------------------
# P32 results archive wiring
# --------------------------------------------------------------------------


def _archive_frame_row(match_id, **overrides):
    """Build one archive match row dict with completed defaults.

    Args:
        match_id: The match id string.
        **overrides: Fields overriding the defaults.

    Returns:
        A dict carrying every archive match column.

    Raises:
        Nothing.
    """
    row = {
        "match_id": match_id,
        "event_name": "Valorant Champions 2026",
        "date": "2026-09-24T05:00:00",
        "team1_id": "A",
        "team1_name": "Archive Team A",
        "team2_id": "B",
        "team2_name": "Archive Team B",
        "team1_score": 2,
        "team2_score": 0,
        "best_of": "Bo3",
        "status": "completed",
    }
    row.update(overrides)
    return row


def _write_test_archive(tmp_path, match_ids=("777",), **kwargs):
    """Write a minimal valid results archive under tmp_path/v1.

    Args:
        tmp_path: The pytest tmp dir.
        match_ids: The archived match ids to include.
        **kwargs: Overrides forwarded to the match/map row builders
            (``matches``, ``maps``, ``abbrev``, ``notes``).

    Returns:
        None.

    Raises:
        OSError: If the archive file cannot be written.
    """
    matches_rows = kwargs.get(
        "matches",
        [_archive_frame_row(mid) for mid in match_ids],
    )
    maps_rows = kwargs.get(
        "maps",
        [
            {
                "match_id": match_ids[0],
                "map_index": 0,
                "map_name": "Ascent",
                "team1_score": 13,
                "team2_score": 5,
            }
        ],
    )
    veto_rows = kwargs.get("veto", [])
    abbrev = kwargs.get("abbrev", {})
    notes = kwargs.get("notes", {})
    payload = results_archive.build_archive_payload(
        pd.DataFrame(matches_rows),
        pd.DataFrame(maps_rows),
        pd.DataFrame(
            veto_rows,
            columns=[
                "match_id",
                "step_index",
                "team",
                "action",
                "map_name",
            ],
        ),
        abbrev,
        match_ids=list(match_ids),
        source={
            "version": "world2026",
            "event_names": ["Valorant Champions 2026"],
            "tables_sha256": {
                "matches.parquet": "m",
                "maps.parquet": "p",
                "veto_actions.parquet": "v",
            },
        },
        no_forecast_notes=notes,
    )
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / "results_archive.json").write_text(
        results_archive.serialize_archive(payload),
        encoding="utf-8",
    )


def _retrospective_log_entry(match_id, cutoff, scheduled_at):
    """Build a schema-2 retrospective entry for a synthetic fixture.

    Args:
        match_id: The fixture match id.
        cutoff: The retrospective cutoff ISO string.
        scheduled_at: The fixture scheduled-at ISO string.

    Returns:
        The schema-2 log entry dict.

    Raises:
        ValueError: If the cutoff is not before scheduled_at.
    """
    team_names = {"A": "Archive Team A", "B": "Archive Team B"}
    fixture = ep.build_fixture(
        _make_result(),
        _make_spec(
            match_id,
            event="Valorant Champions 2026",
            scheduled_at=scheduled_at,
            team_a_id="A",
            team_b_id="B",
        ),
        team_names,
    )
    return forecast_log.build_retrospective_entry(
        fixture,
        logged_at="2026-12-18T12:00:00",
        model_version="retro-world2026-2026-09-24-abcdef123456",
        dataset_version="world2026",
        cutoff=cutoff,
        provenance={"train_before": cutoff[:10]},
    )


def _write_log_entries(tmp_path, entries):
    """Write parsed entries to tmp_path/v1/forecast_log.jsonl.

    Args:
        tmp_path: The pytest tmp dir.
        entries: The entry dicts to write, one per line.

    Returns:
        None.

    Raises:
        OSError: If the log file cannot be written.
    """
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n"
        for entry in entries
    )
    (version_dir / "forecast_log.jsonl").write_text(
        text, encoding="utf-8"
    )


def test_export_results_archive_match_with_retrospective_forecast(
    tmp_path, monkeypatch
):
    # An archived match absent from the version matches table is built
    # from the archive and gets its schema-2 retrospective forecast.
    _write_test_archive(tmp_path, match_ids=("777",))
    entry = _retrospective_log_entry(
        "777",
        cutoff="2026-09-24T00:00:00",
        scheduled_at="2026-09-24T05:00:00",
    )
    _write_log_entries(tmp_path, [entry])
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    matches_df = _export_matches_df([{"match_id": "0"}])
    records, counts = ep.export_results(
        matches_df,
        {"A": "Version Team A", "B": "Version Team B"},
        output_dir=tmp_path,
        version="v1",
    )
    assert counts == {
        "results": 1,
        "results_no_forecast": 0,
        "results_failed": 0,
    }
    record = records[0]
    assert record["match_id"] == "777"
    assert record["forecast"]["forecast_kind"] == "retrospective"
    assert record["forecast"]["cutoff"] == "2026-09-24T00:00:00"
    assert record["comparison"] is not None
    assert record["team_a"]["name"] == "Archive Team A"
    assert record["result"]["maps"][0]["map_name"] == "Ascent"
    contract.validate_completed_fixture(record)


def test_export_results_archive_match_without_entry_is_no_forecast(
    tmp_path, monkeypatch
):
    # An archived match with no log entry is still exported, with
    # forecast None and reason no_logged_forecast.
    _write_test_archive(tmp_path, match_ids=("777",))
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    matches_df = _export_matches_df([{"match_id": "0"}])
    records, counts = ep.export_results(
        matches_df,
        {"A": "Version Team A", "B": "Version Team B"},
        output_dir=tmp_path,
        version="v1",
    )
    assert counts == {
        "results": 1,
        "results_no_forecast": 1,
        "results_failed": 0,
    }
    record = records[0]
    assert record["match_id"] == "777"
    assert record["forecast"] is None
    assert record["no_forecast_reason"] == "no_logged_forecast"


def test_export_results_archive_authoritative_over_version_table(
    tmp_path, monkeypatch
):
    # The same id in both the archive and matches_df is built once from
    # the archive (its team names win) and lazily loads nothing.
    def boom(*args, **kwargs):
        """Fail if the lazy result table loaders are called.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Ignored keyword arguments.

        Returns:
            Nothing; never returns normally.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("result table loader must not be called")

    monkeypatch.setattr(ep.evaluate, "load_maps_table", boom)
    monkeypatch.setattr(ep.evaluate, "load_veto_actions_table", boom)
    _write_test_archive(tmp_path, match_ids=("777",))
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    matches_df = _export_matches_df(
        [
            {
                "match_id": "777",
                "event_name": "Valorant Champions 2026",
                "date": "2026-09-24T05:00:00",
                "team1_id": "A",
                "team1_name": "Version Team A",
                "team2_id": "B",
                "team2_name": "Version Team B",
            }
        ]
    )
    records, counts = ep.export_results(
        matches_df,
        {"A": "Version Team A", "B": "Version Team B"},
        output_dir=tmp_path,
        version="v1",
    )
    assert counts == {
        "results": 1,
        "results_no_forecast": 1,
        "results_failed": 0,
    }
    assert records[0]["team_a"]["name"] == "Archive Team A"
    assert records[0]["team_b"]["name"] == "Archive Team B"


def test_export_results_without_archive_unchanged(tmp_path, monkeypatch):
    # Without an archive the version-table path behaves as before, and
    # nothing in scope still skips the lazy maps/veto loads.
    def boom(*args, **kwargs):
        """Fail if the lazy result table loaders are called.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Ignored keyword arguments.

        Returns:
            Nothing; never returns normally.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("result table loader must not be called")

    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    monkeypatch.setattr(ep.evaluate, "load_maps_table", boom)
    monkeypatch.setattr(ep.evaluate, "load_veto_actions_table", boom)
    matches_df = _export_matches_df([{"match_id": "0"}])
    records, counts = ep.export_results(
        matches_df,
        _team_names(),
        output_dir=tmp_path,
        version="v1",
    )
    assert records == []
    assert counts == {
        "results": 0,
        "results_no_forecast": 0,
        "results_failed": 0,
    }

    monkeypatch.setattr(
        ep.results, "load_results_scope", lambda: ("Scoped Event",)
    )
    _patch_empty_result_tables(monkeypatch)
    matches_df = _export_matches_df(
        [{"match_id": "m1", "event_name": "Scoped Event"}]
    )
    records, counts = ep.export_results(
        matches_df,
        _team_names(),
        output_dir=tmp_path,
        version="v1",
    )
    assert counts == {
        "results": 1,
        "results_no_forecast": 1,
        "results_failed": 0,
    }
    assert records[0]["no_forecast_reason"] == "no_logged_forecast"


def test_export_results_malformed_archive_raises(tmp_path, monkeypatch):
    # A malformed archive is fatal, like a malformed log.
    version_dir = tmp_path / "v1"
    version_dir.mkdir()
    (version_dir / "results_archive.json").write_text(
        "{not json\n", encoding="utf-8"
    )
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    matches_df = _export_matches_df([{"match_id": "0"}])
    with pytest.raises(ValueError):
        ep.export_results(
            matches_df,
            _team_names(),
            output_dir=tmp_path,
            version="v1",
        )


def test_export_results_reads_log_and_archive_from_site_version(
    tmp_path, monkeypatch
):
    # --site-version S: log and archive come from S; the version W
    # supplies tables. With only archived ids no table loads happen.
    def boom(*args, **kwargs):
        """Fail if the lazy result table loaders are called.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Ignored keyword arguments.

        Returns:
            Nothing; never returns normally.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("result table loader must not be called")

    monkeypatch.setattr(ep.evaluate, "load_maps_table", boom)
    monkeypatch.setattr(ep.evaluate, "load_veto_actions_table", boom)
    _write_test_archive(tmp_path, match_ids=("777",))
    entry = _retrospective_log_entry(
        "777",
        cutoff="2026-09-24T00:00:00",
        scheduled_at="2026-09-24T05:00:00",
    )
    _write_log_entries(tmp_path, [entry])
    # A malformed log under W proves it is not read.
    world_dir = tmp_path / "world"
    world_dir.mkdir(parents=True, exist_ok=True)
    (world_dir / "forecast_log.jsonl").write_text(
        "not json\n", encoding="utf-8"
    )
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    matches_df = _export_matches_df([{"match_id": "0"}])
    records, counts = ep.export_results(
        matches_df,
        {"A": "Version Team A", "B": "Version Team B"},
        output_dir=tmp_path,
        version="world",
        site_version="v1",
    )
    assert counts == {
        "results": 1,
        "results_no_forecast": 0,
        "results_failed": 0,
    }
    assert records[0]["match_id"] == "777"
    assert records[0]["forecast"]["forecast_kind"] == "retrospective"
    contract.validate_completed_fixture(records[0])


def test_export_results_tables_stay_on_dataset_version(tmp_path, monkeypatch):
    # With --site-version S, maps/veto tables load from the dataset
    # version W, while the log comes from S.
    seen = []

    def fake_build(match_id, row, maps, veto, entries, team_names,
                   abbrev, counts):
        """Record the table version passed to the row builder.

        Args:
            match_id: The in-scope match id.
            row: The match row dict.
            maps: Map rows passed in.
            veto: Veto rows passed in.
            entries: Log entries.
            team_names: Team name map.
            abbrev: Abbreviation map.
            counts: Result counters.

        Returns:
            ``None`` so the record is excluded.

        Raises:
            Nothing.
        """
        seen.append(match_id)

    def fake_maps(output_dir, version):
        """Record the version used to load maps.

        Args:
            output_dir: The output root.
            version: The dataset version string.

        Returns:
            An empty DataFrame.

        Raises:
            Nothing.
        """
        seen.append(("maps", version))
        return pd.DataFrame({"match_id": []})

    def fake_veto(output_dir, version):
        """Record the version used to load veto actions.

        Args:
            output_dir: The output root.
            version: The dataset version string.

        Returns:
            An empty DataFrame.

        Raises:
            Nothing.
        """
        seen.append(("veto", version))
        return pd.DataFrame({"match_id": []})

    monkeypatch.setattr(ep.evaluate, "load_maps_table", fake_maps)
    monkeypatch.setattr(
        ep.evaluate, "load_veto_actions_table", fake_veto
    )
    monkeypatch.setattr(ep, "_build_result_record", fake_build)
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ("E",))
    site_dir = tmp_path / "site"
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "forecast_log.jsonl").write_text("", encoding="utf-8")
    matches_df = _export_matches_df(
        [{"match_id": "5", "event_name": "E"}]
    )
    records, _ = ep.export_results(
        matches_df,
        {"A": "Team A", "B": "Team B"},
        output_dir=tmp_path,
        version="world",
        site_version="site",
    )
    assert records == []
    assert ("maps", "world") in seen
    assert ("veto", "world") in seen
    assert "5" in seen


def test_export_results_archive_identical_across_dataset_versions(
    tmp_path, monkeypatch
):
    # Archive ids win, so archive-built results are the same whichever
    # dataset version supplies the tables.
    def boom(*args, **kwargs):
        """Fail if the lazy result table loaders are called.

        Args:
            *args: Ignored positional arguments.
            **kwargs: Ignored keyword arguments.

        Returns:
            Nothing; never returns normally.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("result table loader must not be called")

    monkeypatch.setattr(ep.evaluate, "load_maps_table", boom)
    monkeypatch.setattr(ep.evaluate, "load_veto_actions_table", boom)
    _write_test_archive(tmp_path, match_ids=("777",))
    _write_log_entries(tmp_path, [])
    monkeypatch.setattr(ep.results, "load_results_scope", lambda: ())
    matches_df = _export_matches_df([{"match_id": "0"}])
    names = {"A": "Version Team A", "B": "Version Team B"}
    first, _ = ep.export_results(
        matches_df, names, output_dir=tmp_path, version="v1"
    )
    second, _ = ep.export_results(
        matches_df,
        names,
        output_dir=tmp_path,
        version="world",
        site_version="v1",
    )
    assert first == second
    assert len(first) == 1


# --------------------------------------------------------------------------
# Event catalog wiring (P41a)
# --------------------------------------------------------------------------


def test_main_missing_registry_warns_and_uses_fallback_keys(
    tmp_path, monkeypatch, caplog
):
    # (a) Missing registry: export succeeds with a WARNING and events
    # still listed using n- fallback keys.
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1")],
        ["--as-of-date", "2026-09-01T00:00:00"],
        stub,
    )
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(artifact) is None
    assert any(
        "tracked events file" in record.getMessage()
        and "not found" in record.getMessage()
        for record in caplog.records
    )
    fixture = artifact["fixtures"][0]
    event = artifact["events"][0]
    assert event["event_id"] is None
    assert event["key"].startswith("n-")
    assert fixture["event_id"] is None
    assert fixture["event_key"] == event["key"]


def test_main_malformed_registry_warns_and_succeeds(
    tmp_path, monkeypatch, caplog
):
    # (b) Malformed registry JSON: export succeeds with a WARNING.
    registry_path = tmp_path / "bad_registry.json"
    registry_path.write_text("{not json", encoding="utf-8")
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(
        tmp_path,
        monkeypatch,
        [_good_record("1")],
        [
            "--as-of-date", "2026-09-01T00:00:00",
            "--tracked-events", str(registry_path),
        ],
        stub,
    )
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(artifact) is None
    assert any(
        "not valid JSON" in record.getMessage()
        for record in caplog.records
    )
    assert artifact["events"][0]["event_id"] is None


def test_main_registry_resolves_fixture_event_metadata(
    tmp_path, monkeypatch
):
    # (c) A registry entry naming a fixture's event sets the fixture's
    # event_id and the event summary carries kind/region/season.
    registry_path = tmp_path / "registry.json"
    _write_json(
        registry_path,
        {
            "schema_version": 1,
            "events": [
                {
                    "id": 4242,
                    "slug": "vct-2027-emea-kickoff",
                    "name": "VCT 2027: EMEA Kickoff",
                    "region": "emea",
                    "kind": "regional",
                    "season": 2027,
                    "status": "upcoming",
                    "source": "pinned",
                }
            ],
        },
    )
    record = {
        "match_id": "1",
        "event": "VCT 2027: EMEA Kickoff",
        "scheduled_at": "2026-10-01T10:00:00",
        "best_of": "Bo3",
        "team_a_id": "A",
        "team_b_id": "B",
    }
    stub = _StubPredictor(results=[_make_result()])
    _run_export_main(
        tmp_path,
        monkeypatch,
        [record],
        [
            "--as-of-date", "2026-09-01T00:00:00",
            "--tracked-events", str(registry_path),
        ],
        stub,
    )
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    fixture = artifact["fixtures"][0]
    event = artifact["events"][0]
    assert fixture["event_id"] == 4242
    assert fixture["event_key"] == "4242"
    assert event == {
        "key": "4242",
        "event_id": 4242,
        "name": "VCT 2027: EMEA Kickoff",
        "kind": "regional",
        "region": "emea",
        "season": 2027,
        "status": "upcoming",
        "first_match_at": "2026-10-01T10:00:00",
        "last_match_at": "2026-10-01T10:00:00",
        "n_fixtures": 1,
        "n_results": 0,
    }


def test_main_results_get_event_identity(tmp_path, monkeypatch):
    # (d) Completed results receive event_id/event_key from the catalog.
    _write_test_archive(
        tmp_path,
        match_ids=("777",),
        matches=[_archive_frame_row("777")],
    )
    registry_path = tmp_path / "registry.json"
    _write_json(
        registry_path,
        {
            "schema_version": 1,
            "events": [
                {
                    "id": 2766,
                    "slug": "valorant-champions-2026",
                    "name": "Valorant Champions 2026",
                    "region": "international",
                    "kind": "champions",
                    "season": 2026,
                    "status": "completed",
                    "source": "pinned",
                }
            ],
        },
    )
    stub = _StubPredictor(results=[])
    _run_export_main(
        tmp_path,
        monkeypatch,
        [],
        [
            "--as-of-date", "2026-09-01T00:00:00",
            "--tracked-events", str(registry_path),
        ],
        stub,
    )
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    result = artifact["results"][0]
    assert result["event"] == "Valorant Champions 2026"
    assert result["event_id"] == 2766
    assert result["event_key"] == "2766"
    assert artifact["events"][0]["status"] == "completed"


def test_load_event_catalog_merges_config_scope_and_ignores_unknown(
    tmp_path,
):
    # (e) A tmp config scope resolves a scope-only event; an unknown
    # dataset version falls back to the registry only.
    config = json.loads(
        (ep.REPO_ROOT / "config.json").read_text(encoding="utf-8")
    )
    config["event_scopes"]["testscope"] = {
        "cache_db": "cache/vlr_cache_testscope.sqlite3",
        "events": [
            {
                "id": 1234,
                "name": "Scope Cup 2026",
                "region": "emea",
                "url": (
                    "https://www.vlr.gg/event/matches/1234/"
                    "scope-cup/?group=completed"
                ),
            }
        ],
    }
    config_path = tmp_path / "config.json"
    _write_json(config_path, config)
    registry_path = tmp_path / "registry.json"
    _write_json(
        registry_path,
        {
            "schema_version": 1,
            "events": [
                {
                    "id": 4321,
                    "name": "Registry Cup 2026",
                    "region": "pacific",
                    "kind": "regional",
                    "season": 2026,
                    "status": "upcoming",
                }
            ],
        },
    )
    catalog = ep.load_event_catalog(
        registry_path, "testscope", config_path=config_path
    )
    scope_meta = catalog.lookup("Scope Cup 2026")
    assert scope_meta is not None
    assert scope_meta.event_id == 1234
    assert scope_meta.region == "emea"
    assert scope_meta.source == "scope"
    assert catalog.lookup("Registry Cup 2026").event_id == 4321
    unknown = ep.load_event_catalog(
        registry_path, "no-such-version", config_path=config_path
    )
    assert unknown.lookup("Registry Cup 2026").event_id == 4321
    assert unknown.lookup("Scope Cup 2026") is None


# --------------------------------------------------------------------------
# Data backing (P43, plan#7)
# --------------------------------------------------------------------------


def _write_team_tables(version_dir, *, with_identities=True):
    """Write tiny matches/maps (and optional identities) tables.

    Args:
        version_dir: The dataset-version directory to write under.
        with_identities: Whether to write ``team_identities.parquet``.

    Returns:
        None.

    Raises:
        OSError: If a parquet file cannot be written.
    """
    version_dir.mkdir(parents=True, exist_ok=True)
    matches_rows = [
        {
            "match_id": "m1",
            "date": "2026-01-01",
            "status": "completed",
            "team1_id": "100",
            "team2_id": "300",
        },
        {
            "match_id": "m2",
            "date": "2026-01-10",
            "status": "completed",
            "team1_id": "101",
            "team2_id": "301",
        },
        {
            "match_id": "m3",
            "date": "2026-02-10",
            "status": "completed",
            "team1_id": "100",
            "team2_id": "302",
        },
        {
            "match_id": "m4",
            "date": "2026-03-01",
            "status": "cancelled",
            "team1_id": "100",
            "team2_id": "303",
        },
    ]
    maps_rows = [
        {"match_id": "m1", "map_index": 0, "map_name": "Ascent",
         "winner": "300"},
        {"match_id": "m1", "map_index": 1, "map_name": "Haven",
         "winner": "100"},
        {"match_id": "m1", "map_index": 2, "map_name": "Split",
         "winner": None},
        {"match_id": "m2", "map_index": 0, "map_name": "Ascent",
         "winner": "101"},
        {"match_id": "m3", "map_index": 0, "map_name": "Ascent",
         "winner": "100"},
        {"match_id": "m4", "map_index": 0, "map_name": "Ascent",
         "winner": "100"},
    ]
    pd.DataFrame(matches_rows).to_parquet(
        version_dir / "matches.parquet", index=False
    )
    pd.DataFrame(maps_rows).to_parquet(
        version_dir / "maps.parquet", index=False
    )
    if with_identities:
        identity_rows = [
            {"match_id": "m1", "side": 1, "team_id": "100",
             "team_identity_id": "identA"},
            {"match_id": "m1", "side": 2, "team_id": "300",
             "team_identity_id": "ident300"},
            {"match_id": "m2", "side": 1, "team_id": "101",
             "team_identity_id": "identA"},
            {"match_id": "m2", "side": 2, "team_id": "301",
             "team_identity_id": "ident301"},
            {"match_id": "m3", "side": 1, "team_id": "100",
             "team_identity_id": "identA"},
            {"match_id": "m3", "side": 2, "team_id": "302",
             "team_identity_id": "ident302"},
            {"match_id": "m4", "side": 1, "team_id": "100",
             "team_identity_id": "identA"},
            {"match_id": "m4", "side": 2, "team_id": "303",
             "team_identity_id": "ident303"},
        ]
        pd.DataFrame(identity_rows).to_parquet(
            version_dir / "team_identities.parquet", index=False
        )


def test_make_team_history_with_identities(tmp_path):
    # With identities, counts are strict-prior completed matches and
    # finished maps keyed on the identity feature key; cancelled
    # matches and winner-null maps are ignored; an unseen id is (0,0);
    # an identity-linked page id reads the shared identity history.
    version_dir = tmp_path / "v1"
    _write_team_tables(version_dir, with_identities=True)
    history = ep.make_team_history(tmp_path, "v1")
    assert history is not None
    cutoff = "2026-02-05T00:00:00"
    assert history("100", cutoff) == (2, 3)
    assert history("101", cutoff) == (2, 3)
    assert history("300", cutoff) == (1, 2)
    assert history("999", cutoff) == (0, 0)
    # At exactly m3's date, m3 is excluded (strict <).
    assert history("100", "2026-02-10T00:00:00") == (2, 3)
    # Cancelled m4 never counts.
    assert history("100", "2026-06-01T00:00:00") == (3, 4)


def test_make_team_history_without_identities_falls_back_to_raw_ids(
    tmp_path, caplog
):
    # Missing team_identities.parquet falls back to raw page ids and
    # logs one INFO line.
    version_dir = tmp_path / "v1"
    _write_team_tables(version_dir, with_identities=False)
    with caplog.at_level(
        logging.INFO, logger="drivers.export_predictions"
    ):
        history = ep.make_team_history(tmp_path, "v1")
    assert history is not None
    assert history("100", "2026-02-05T00:00:00") == (1, 2)
    assert "team_identities.parquet missing" in caplog.text


def test_make_team_history_missing_tables_returns_none(tmp_path, caplog):
    # Missing tables return None plus a WARNING (fail-soft).
    with caplog.at_level(
        logging.WARNING, logger="drivers.export_predictions"
    ):
        history = ep.make_team_history(tmp_path, "v1")
    assert history is None
    assert "data backing disabled" in caplog.text


def test_main_missing_maps_ships_null_data_backing(tmp_path, monkeypatch,
                                                   caplog):
    # The export still succeeds when maps are missing and ships
    # data_backing: null on every fixture.
    stub = _StubPredictor(results=[_make_result()])
    with caplog.at_level(
        logging.WARNING, logger="drivers.export_predictions"
    ):
        _run_export_main(
            tmp_path,
            monkeypatch,
            [_good_record("1")],
            ["--as-of-date", "2026-09-01T00:00:00"],
            stub,
        )
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(artifact) is None
    assert artifact["fixtures"][0]["data_backing"] is None
    assert "data backing disabled" in caplog.text


def test_results_forecast_data_backing_uses_its_cutoff(tmp_path):
    # Fixtures use generated_at and results forecasts use cutoff: with
    # tables where a match lands between cutoff and generated_at, the
    # fixture sees it and the result forecast does not.
    version_dir = tmp_path / "v1"
    _write_team_tables(version_dir, with_identities=False)
    # Replace the helper tables with A/B history around the two dates.
    pd.DataFrame(
        [
            {"match_id": "m0", "date": "2026-01-01",
             "status": "completed", "team1_id": "A", "team2_id": "B"},
            {"match_id": "m1", "date": "2026-09-11",
             "status": "completed", "team1_id": "A", "team2_id": "B"},
        ]
    ).to_parquet(version_dir / "matches.parquet", index=False)
    pd.DataFrame(
        [
            {"match_id": "m0", "map_index": 0, "map_name": "Ascent",
             "winner": "A"},
            {"match_id": "m0", "map_index": 1, "map_name": "Haven",
             "winner": "B"},
            {"match_id": "m1", "map_index": 0, "map_name": "Ascent",
             "winner": "A"},
        ]
    ).to_parquet(version_dir / "maps.parquet", index=False)
    fixture = ep.build_fixture(
        _make_result(),
        _make_spec(
            "9001",
            event="Stage 3",
            scheduled_at="2026-09-14T10:00:00",
        ),
        _team_names(),
    )
    frozen = ep.build_fixture(
        _make_result(),
        _make_spec(
            "9101",
            event="Stage 3",
            scheduled_at="2026-09-10T11:00:00",
        ),
        _team_names(),
    )
    log_artifact = {
        "generated_at": "2026-09-09T00:00:00",
        "model_version": "model-x",
        "dataset_version": "v1",
    }
    entry = forecast_log.build_entry(log_artifact, frozen)
    match_row = {
        "match_id": "9101",
        "event_name": "Stage 3",
        "scheduled_at_iso": "2026-09-10T11:00:00",
        "team1_id": "A",
        "team2_id": "B",
        "team1_score": 2,
        "team2_score": 1,
        "best_of": "Bo3",
    }
    maps_rows = pd.DataFrame(
        [
            {"map_index": 0, "map_name": "Ascent",
             "team1_score": 13, "team2_score": 5},
            {"map_index": 1, "map_name": "Haven",
             "team1_score": 10, "team2_score": 13},
            {"map_index": 2, "map_name": "Sunset",
             "team1_score": 13, "team2_score": 9},
        ]
    )
    veto_rows = pd.DataFrame(
        columns=[
            "match_id",
            "step_index",
            "team",
            "action",
            "map_name",
        ]
    )
    record = results.build_completed_fixture(
        match_row,
        maps_rows,
        veto_rows,
        [entry],
        _team_names(),
        {"TA": "A", "TB": "B"},
    )
    history = ep.make_team_history(tmp_path, "v1")
    assert history is not None
    level_stats: dict = {}
    artifact = ep.build_artifact(
        [fixture],
        generated_at="2026-09-13T10:00:00",
        model_version="model-x",
        dataset_version="v1",
        knobs={"n_samples": 30, "seed": 5, "ci_level": 0.9,
               "top_n": 10},
        intervals_present=False,
        results=[record],
        team_history=history,
        level_stats=level_stats,
    )
    assert contract.validate_artifact(artifact) is None
    fixture_backing = artifact["fixtures"][0]["data_backing"]
    forecast_backing = artifact["results"][0]["forecast"]["data_backing"]
    assert fixture_backing["team_a"] == {
        "matches": 2, "maps": 3, "cold_start": False,
    }
    assert forecast_backing["team_a"] == {
        "matches": 1, "maps": 2, "cold_start": False,
    }
    assert fixture_backing["level"] == "limited"
    assert forecast_backing["level"] == "limited"
    assert level_stats["backing_limited"] == 2


def test_main_sidecar_without_summary_form_ships_empty_metrics(
    tmp_path, monkeypatch, caplog
):
    # Sidecar present but the summary carries no map_model_form: the
    # export warns naming both and ships metrics {} (D5b).
    _write_model_form_sidecar(tmp_path, "m48_sep_wide")
    _write_metrics_summary(tmp_path, _metrics_summary())
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(tmp_path, monkeypatch, [_good_record()], [], stub)
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert artifact["metrics"] == {}
    assert "map_model_form" in caplog.text
    assert "m48_sep_wide" in caplog.text


def test_main_sidecar_with_differing_summary_form_ships_empty_metrics(
    tmp_path, monkeypatch, caplog
):
    # A summary describing another model form is not embedded either.
    _write_model_form_sidecar(tmp_path, "m48_sep_wide")
    summary = _metrics_summary()
    summary["map_model_form"] = "m48_other"
    _write_metrics_summary(tmp_path, summary)
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(tmp_path, monkeypatch, [_good_record()], [], stub)
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert artifact["metrics"] == {}
    assert "m48_other" in caplog.text
    assert "m48_sep_wide" in caplog.text


def test_main_matching_model_form_embeds_summary_verbatim(
    tmp_path, monkeypatch, caplog
):
    # Sidecar and summary carrying the same form: embedded verbatim and
    # no form-mismatch warning.
    _write_model_form_sidecar(tmp_path, "m48_sep_wide")
    summary = _metrics_summary()
    summary["map_model_form"] = "m48_sep_wide"
    _write_metrics_summary(tmp_path, summary)
    stub = _StubPredictor(results=[_make_result()])
    caplog.set_level(logging.WARNING)
    _run_export_main(tmp_path, monkeypatch, [_good_record()], [], stub)
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(encoding="utf-8")
    )
    assert artifact["metrics"] == summary
    assert "map_model_form" not in caplog.text


def test_make_team_history_pre_debut_overrides_follow_key(tmp_path):
    # A continue override maps page 200 to identA's history; a new
    # override maps page 101 to a fresh key with zero history.
    version_dir = tmp_path / "v1"
    _write_team_tables(version_dir, with_identities=True)
    entries = {
        "200": identity_keys.PreDebutEntry(
            page_id="200", decision="continue", key="identA",
            page_last_side=None,
        ),
        "101": identity_keys.PreDebutEntry(
            page_id="101", decision="new", key="101@predebut",
            page_last_side=pd.Timestamp("2026-01-10"),
        ),
    }
    history = ep.make_team_history(
        tmp_path, "v1", pre_debut_entries=entries
    )
    assert history is not None
    cutoff = "2026-02-05T00:00:00"
    assert history("200", cutoff) == (2, 3)
    assert history("101", cutoff) == (0, 0)


def _write_pre_debut_export_tables(version_dir):
    """Write tiny export tables for pre-debut override tests.

    Args:
        version_dir: The dataset-version directory to write under.

    Returns:
        Nothing.

    Raises:
        OSError: If a parquet file cannot be written.
    """
    version_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "match_id": "m1",
                "event_name": "Other Event",
                "date": "2026-01-01",
                "status": "completed",
                "team1_id": "100",
                "team1_name": "Team 100",
                "team2_id": "400",
                "team2_name": "Team 400",
                "team1_score": 2,
                "team2_score": 1,
                "best_of": "Bo3",
            }
        ]
    ).to_parquet(version_dir / "matches.parquet", index=False)
    pd.DataFrame(
        [
            {
                "match_id": "m1",
                "map_index": 0,
                "map_name": "Ascent",
                "winner": "100",
                "team1_score": 13,
                "team2_score": 11,
            }
        ]
    ).to_parquet(version_dir / "maps.parquet", index=False)
    pd.DataFrame(
        [
            {"match_id": "m1", "side": 1, "team_id": "100",
             "team_name": "Team 100", "team_identity_id": "identA"},
            {"match_id": "m1", "side": 2, "team_id": "400",
             "team_name": "Team 400", "team_identity_id": "ident400"},
        ]
    ).to_parquet(version_dir / "team_identities.parquet", index=False)


def _pre_debut_result(
    team_a="200", team_b="999", *, include_ranked=False
):
    """Build a stub result whose veto actions name the given teams.

    Args:
        team_a: The team id or feature key substituted for action team
            ``A``.
        team_b: The team id or feature key substituted for action team
            ``B``.
        include_ranked: Whether to attach one ranked veto entry whose
            fixed sequence uses the same mapped teams.

    Returns:
        A synthetic :class:`drivers.predict.PredictionResult`.

    Raises:
        Nothing.
    """
    mapping = {"A": team_a, "B": team_b}
    actions = tuple(
        SimulatedVetoAction(
            action.step_index,
            None if action.team is None else mapping[action.team],
            action.action,
            action.map_name,
        )
        for action in _make_actions()
    )
    if not include_ranked:
        return _make_result(predicted_veto=actions)
    ranked = _make_ranked_entry(
        actions, _make_series((0.4, 0.3, 0.2, 0.1), 3)
    )
    return _make_result(predicted_veto=actions, top_vetos=(ranked,))


def _pre_debut_export_record():
    """Return one future fixture record for the override export test.

    Returns:
        A fixture record dict with page 200 against unknown page 999.

    Raises:
        Nothing.
    """
    return {
        "match_id": "9001",
        "event": "VCT 2027: EMEA Kickoff",
        "scheduled_at": "2026-12-20T12:00:00",
        "best_of": "Bo3",
        "team_a_id": "200",
        "team_b_id": "999",
        "team_a_name": "New 200",
        "team_b_name": "New 999",
    }


def _pre_debut_export_argv(tmp_path, fixtures_path, artifact_path):
    """Build the export CLI argv for the override tests.

    Args:
        tmp_path: The pytest tmp dir.
        fixtures_path: The fixtures file path.
        artifact_path: The pre-debut artifact path.

    Returns:
        The argv list (without the program name).

    Raises:
        Nothing.
    """
    return [
        "--output-dir", str(tmp_path),
        "--version", "v1",
        "--fixtures", str(fixtures_path),
        "--as-of-date", "2026-12-01T00:00:00",
        "--tracked-events", str(tmp_path / "no_events.json"),
        "--branding-overrides", str(tmp_path / "no_branding.json"),
        "--logo-root", str(tmp_path / "no_logo_root"),
        "--pre-debut-identities", str(artifact_path),
    ]


def test_main_pre_debut_override_summary_and_backing(
    tmp_path, monkeypatch, caplog
):
    # A present artifact loads, reaches the Predictor constructor and
    # make_team_history, logs one override line, adds the fixture-side
    # counts to the summary, and changes the data-backing counts.
    _write_pre_debut_export_tables(tmp_path / "v1")
    fixtures = tmp_path / "fixtures.json"
    _write_json(
        fixtures, {"fixtures": [_pre_debut_export_record()]}
    )
    pre_artifact = tmp_path / "pre.json"
    pre_artifact.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_version": "v1",
                "entries": [
                    {
                        "page_id": "200",
                        "decision": "continue",
                        "key": "100",
                        "page_last_side": None,
                        "retained": 3,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    stub = _StubPredictor(
        results=[_pre_debut_result("100", "999", include_ranked=True)]
    )
    monkeypatch.setattr(ep.predict, "Predictor", stub)
    caplog.set_level(logging.INFO)
    ep.main(
        _pre_debut_export_argv(tmp_path, fixtures, pre_artifact)
    )
    assert len(stub.construction_kwargs) == 1
    sent = stub.construction_kwargs[0]["pre_debut_entries"]
    assert sent["200"].decision == "continue"
    assert sent["200"].key == "100"
    assert (
        "fixture 9001 pre-debut override: page=200 decision=continue "
        "key=100 retained=3" in caplog.text
    )
    assert "pre_debut_continue=1 pre_debut_new=0" in caplog.text
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(
            encoding="utf-8"
        )
    )
    fixture = artifact["fixtures"][0]
    backing = fixture["data_backing"]
    assert backing["team_a"] == {
        "matches": 1, "maps": 1, "cold_start": False,
    }
    action = fixture["overall"]["greedy_veto"][0]
    assert action["team"] == "200"
    assert action["team_name"] == "New 200"
    allowed = {fixture["team_a"]["id"], fixture["team_b"]["id"]}
    sequences = [fixture["overall"]["greedy_veto"]] + [
        entry["actions"] for entry in fixture["top_vetos"]
    ]
    for sequence in sequences:
        for step in sequence:
            if step["team"] is not None:
                assert step["team"] in allowed
                assert step["team_name"] in {
                    "New 200", "New 999",
                }


# A continue page's override key keeps its own page id and the source
# page's name stays its own even when the source page is also a fixture.
def test_main_pre_debut_override_keeps_source_page_name(
    tmp_path, monkeypatch
):
    _write_pre_debut_export_tables(tmp_path / "v1")
    fixtures = tmp_path / "fixtures.json"
    _write_json(
        fixtures,
        {
            "fixtures": [
                _pre_debut_export_record(),
                {
                    "match_id": "9002",
                    "event": "VCT 2027: EMEA Kickoff",
                    "scheduled_at": "2026-12-21T12:00:00",
                    "best_of": "Bo3",
                    "team_a_id": "100",
                    "team_b_id": "400",
                    "team_a_name": "Scraped 100",
                    "team_b_name": "Scraped 400",
                },
            ]
        },
    )
    pre_artifact = tmp_path / "pre.json"
    pre_artifact.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_version": "v1",
                "entries": [
                    {
                        "page_id": "200",
                        "decision": "continue",
                        "key": "100",
                        "page_last_side": None,
                    },
                    {
                        "page_id": "100",
                        "decision": "new",
                        "key": "100@predebut",
                        "page_last_side": "2026-01-01T00:00:00",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    stub = _StubPredictor(
        results=[
            _pre_debut_result("100", "999", include_ranked=True),
            _pre_debut_result(
                "100@predebut", "400", include_ranked=True
            ),
        ]
    )
    monkeypatch.setattr(ep.predict, "Predictor", stub)
    ep.main(_pre_debut_export_argv(tmp_path, fixtures, pre_artifact))
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(
            encoding="utf-8"
        )
    )
    first, second = artifact["fixtures"]
    assert first["team_a"]["id"] == "200"
    assert first["team_a"]["name"] == "New 200"
    assert first["team_b"]["id"] == "999"
    assert first["team_b"]["name"] == "New 999"
    assert second["team_a"]["id"] == "100"
    assert second["team_a"]["name"] == "Team 100"
    assert second["team_b"]["id"] == "400"
    assert second["team_b"]["name"] == "Team 400"
    allowed = {
        first["match_id"]: {"200", "999"},
        second["match_id"]: {"100", "400"},
    }
    for fixture in (first, second):
        sequences = [fixture["overall"]["greedy_veto"]] + [
            entry["actions"] for entry in fixture["top_vetos"]
        ]
        for sequence in sequences:
            for step in sequence:
                if step["team"] is not None:
                    assert step["team"] in allowed[fixture["match_id"]]
    second_action = second["overall"]["greedy_veto"][0]
    assert second_action["team"] == "100"
    assert second_action["team_name"] == "Team 100"
    serialized = json.dumps(artifact)
    assert "100@predebut" not in serialized


def test_main_missing_or_malformed_pre_debut_artifact_is_nonfatal(
    tmp_path, monkeypatch, caplog
):
    # A missing or malformed artifact logs INFO/WARNING, runs without
    # overrides, and still writes a valid artifact.
    _write_pre_debut_export_tables(tmp_path / "v1")
    fixtures = tmp_path / "fixtures.json"
    _write_json(
        fixtures, {"fixtures": [_pre_debut_export_record()]}
    )
    missing = tmp_path / "missing_pre.json"
    stub = _StubPredictor(results=[_pre_debut_result()])
    monkeypatch.setattr(ep.predict, "Predictor", stub)
    caplog.set_level(logging.INFO)
    ep.main(_pre_debut_export_argv(tmp_path, fixtures, missing))
    assert "not found" in caplog.text
    assert "pre_debut_entries" not in stub.construction_kwargs[0]
    assert "pre_debut_continue=0 pre_debut_new=0" in caplog.text
    bad = tmp_path / "bad_pre.json"
    bad.write_text("{not json", encoding="utf-8")
    stub2 = _StubPredictor(results=[_pre_debut_result()])
    monkeypatch.setattr(ep.predict, "Predictor", stub2)
    caplog.clear()
    ep.main(_pre_debut_export_argv(tmp_path, fixtures, bad))
    assert "malformed" in caplog.text
    assert "pre_debut_entries" not in stub2.construction_kwargs[0]
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(
            encoding="utf-8"
        )
    )
    contract.validate_artifact(artifact)


# --------------------------------------------------------------------------
# M55c2 D7: cold-start priors artifact loading and export wiring
# --------------------------------------------------------------------------


def _write_cold_start_artifact(
    path, *, version="v1", max_date="2026-01-01T00:00:00",
    entries=None,
):
    """Write one cold-start priors artifact JSON.

    Args:
        path: Destination path.
        version: The ``dataset_version`` field.
        max_date: The ``dataset_max_date`` field.
        entries: The entries list (defaults to one fixture-cold entry).

    Returns:
        Nothing.

    Raises:
        OSError: If the file cannot be written.
    """
    if entries is None:
        entries = [
            {
                "key": "999", "kind": "fixture_cold",
                "page_id": "999", "prior": 1510.0,
            }
        ]
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_version": version,
                "dataset_max_date": max_date,
                "entries": entries,
            }
        ),
        encoding="utf-8",
    )


def test_load_cold_start_priors_soft_cases(tmp_path, caplog):
    # Missing -> INFO/None; malformed -> WARNING/None; non-model-form
    # -> WARNING/None; wrong version or stale date -> WARNING/None; no
    # entries -> INFO/None; valid -> the mapping.
    missing = tmp_path / "missing.json"
    caplog.set_level(logging.INFO)
    with caplog.at_level(logging.INFO):
        assert ep.load_cold_start_priors_soft(
            missing, version="v1", dataset_max_date="2026-01-01T00:00:00",
            is_model_form=True,
        ) is None
    assert any(
        r.levelname == "INFO" and "not found" in r.message
        for r in caplog.records
    )

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert ep.load_cold_start_priors_soft(
            bad, version="v1", dataset_max_date="2026-01-01T00:00:00",
            is_model_form=True,
        ) is None
    assert any(
        r.levelname == "WARNING" and "malformed" in r.message
        for r in caplog.records
    )

    valid = tmp_path / "valid.json"
    _write_cold_start_artifact(valid)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert ep.load_cold_start_priors_soft(
            valid, version="v1", dataset_max_date="2026-01-01T00:00:00",
            is_model_form=False,
        ) is None
    assert any(
        r.levelname == "WARNING" and "non-model-form" in r.message
        for r in caplog.records
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert ep.load_cold_start_priors_soft(
            valid, version="other",
            dataset_max_date="2026-01-01T00:00:00",
            is_model_form=True,
        ) is None
    assert any(
        r.levelname == "WARNING" and "stale" in r.message
        for r in caplog.records
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert ep.load_cold_start_priors_soft(
            valid, version="v1", dataset_max_date="2026-02-02T00:00:00",
            is_model_form=True,
        ) is None
    assert any(
        r.levelname == "WARNING" and "stale" in r.message
        for r in caplog.records
    )

    empty = tmp_path / "empty.json"
    _write_cold_start_artifact(empty, entries=[])
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert ep.load_cold_start_priors_soft(
            empty, version="v1", dataset_max_date="2026-01-01T00:00:00",
            is_model_form=True,
        ) is None
    assert any(
        r.levelname == "INFO" and "no entries" in r.message
        for r in caplog.records
    )

    assert ep.load_cold_start_priors_soft(
        valid, version="v1", dataset_max_date="2026-01-01T00:00:00",
        is_model_form=True,
    ) == {"999": 1510.0}


def _cold_start_export_setup(tmp_path, monkeypatch):
    """Write tiny export tables plus a valid model_form sidecar.

    Args:
        tmp_path: The pytest temporary directory.
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        A ``(fixtures_path, cold_path)`` pair.

    Raises:
        Nothing.
    """
    from drivers import train_model_form

    _write_pre_debut_export_tables(tmp_path / "v1")
    (tmp_path / "v1" / "model_form.json").write_text(
        json.dumps(
            train_model_form.model_form_artifact("m48_sep_wide")
        ),
        encoding="utf-8",
    )
    fixtures = tmp_path / "fixtures.json"
    _write_json(fixtures, {"fixtures": [_pre_debut_export_record()]})
    cold_path = tmp_path / "cold_start_priors.json"
    _write_cold_start_artifact(cold_path)
    return fixtures, cold_path


def test_main_valid_cold_start_priors_reach_predictor_and_log(
    tmp_path, monkeypatch, caplog
):
    # A valid artifact is passed as cold_start_priors= to Predictor,
    # logs one line per used fixture-cold entry, and the summary line
    # ends with cold_start_priors=<n>.
    fixtures, cold_path = _cold_start_export_setup(tmp_path, monkeypatch)
    stub = _StubPredictor(results=[_pre_debut_result()])
    monkeypatch.setattr(ep.predict, "Predictor", stub)
    caplog.set_level(logging.INFO)
    argv = _pre_debut_export_argv(
        tmp_path, fixtures, tmp_path / "missing_pre.json"
    ) + ["--cold-start-priors", str(cold_path)]
    ep.main(argv)
    assert stub.construction_kwargs[0]["cold_start_priors"] == {
        "999": 1510.0
    }
    assert "fixture 9001 cold-start prior: page=999 key=999" in (
        caplog.text
    )
    summary_lines = [
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("exported ")
    ]
    assert summary_lines[-1].endswith("cold_start_priors=1")


def test_main_cold_start_priors_missing_or_stale_runs_flat(
    tmp_path, monkeypatch, caplog
):
    # Missing or stale artifact -> flat Predictor (no kwarg), summary
    # ends with cold_start_priors=0.
    fixtures, cold_path = _cold_start_export_setup(tmp_path, monkeypatch)
    stub = _StubPredictor(results=[_pre_debut_result()])
    monkeypatch.setattr(ep.predict, "Predictor", stub)
    caplog.set_level(logging.INFO)
    argv = _pre_debut_export_argv(
        tmp_path, fixtures, tmp_path / "missing_pre.json"
    ) + ["--cold-start-priors", str(tmp_path / "missing.json")]
    ep.main(argv)
    assert "cold_start_priors" not in stub.construction_kwargs[0]
    summary_lines = [
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("exported ")
    ]
    assert summary_lines[-1].endswith("cold_start_priors=0")

    # Stale max date -> WARNING and flat.
    _write_cold_start_artifact(
        cold_path, max_date="2020-01-01T00:00:00"
    )
    stub2 = _StubPredictor(results=[_pre_debut_result()])
    monkeypatch.setattr(ep.predict, "Predictor", stub2)
    caplog.clear()
    argv2 = _pre_debut_export_argv(
        tmp_path, fixtures, tmp_path / "missing_pre.json"
    ) + ["--cold-start-priors", str(cold_path)]
    ep.main(argv2)
    assert "cold_start_priors" not in stub2.construction_kwargs[0]
    assert any(
        r.levelname == "WARNING" and "stale" in r.message
        for r in caplog.records
    )


def test_main_predictor_failure_with_priors_falls_back_flat(
    tmp_path, monkeypatch, caplog
):
    # If Predictor construction with priors raises ValueError/TypeError,
    # the export logs a WARNING and retries without priors.
    fixtures, cold_path = _cold_start_export_setup(tmp_path, monkeypatch)
    stub = _StubPredictor(results=[_pre_debut_result()])
    seen = []

    def factory(output_dir, version, *, n_samples, seed, ci_level,
                **kwargs):
        """Fail when priors are passed, else return the stub.

        Args:
            output_dir: Forwarded output directory.
            version: Forwarded version.
            n_samples: Forwarded sample count.
            seed: Forwarded seed.
            ci_level: Forwarded interval level.
            **kwargs: Extra construction keywords.

        Returns:
            The stub Predictor instance on the priors-free retry.

        Raises:
            ValueError: When ``cold_start_priors`` is passed.
        """
        seen.append(dict(kwargs))
        if "cold_start_priors" in kwargs:
            raise ValueError("priors rejected")
        return stub

    monkeypatch.setattr(ep.predict, "Predictor", factory)
    caplog.set_level(logging.INFO)
    argv = _pre_debut_export_argv(
        tmp_path, fixtures, tmp_path / "missing_pre.json"
    ) + ["--cold-start-priors", str(cold_path)]
    ep.main(argv)
    assert len(seen) == 2
    assert "cold_start_priors" in seen[0]
    assert "cold_start_priors" not in seen[1]
    assert any(
        r.levelname == "WARNING"
        and "with cold-start priors failed" in r.message
        for r in caplog.records
    )
    summary_lines = [
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("exported ")
    ]
    assert summary_lines[-1].endswith("cold_start_priors=0")


# predictor_inputs reproduces main's default-path soft loads: a tmp
# version with pre-debut and cold-start artifacts returns the exact
# objects main passes to predict.Predictor.
def test_predictor_inputs_matches_main_default_paths(
    tmp_path, monkeypatch
):
    fixtures, _cold_path = _cold_start_export_setup(
        tmp_path, monkeypatch
    )
    _write_cold_start_artifact(
        tmp_path / "v1" / "cold_start_priors.json"
    )
    pre_path = tmp_path / "v1" / "pre_debut_identities.json"
    pre_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_version": "v1",
                "entries": [
                    {
                        "page_id": "200",
                        "decision": "continue",
                        "key": "100",
                        "page_last_side": None,
                        "retained": 3,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    expected_pre, expected_cold = ep.predictor_inputs(tmp_path, "v1")
    assert expected_pre is not None
    assert expected_cold == {"999": 1510.0}

    stub = _StubPredictor(results=[_pre_debut_result()])
    monkeypatch.setattr(ep.predict, "Predictor", stub)
    argv = [
        "--output-dir", str(tmp_path),
        "--version", "v1",
        "--fixtures", str(fixtures),
        "--as-of-date", "2026-12-01T00:00:00",
        "--tracked-events", str(tmp_path / "no_events.json"),
        "--branding-overrides", str(tmp_path / "no_branding.json"),
        "--logo-root", str(tmp_path / "no_logo_root"),
    ]
    ep.main(argv)
    kwargs = stub.construction_kwargs[0]
    assert kwargs["pre_debut_entries"] == expected_pre
    assert kwargs["cold_start_priors"] == expected_cold
