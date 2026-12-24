"""Synthetic tests for drivers/shadow_era.py (M45, task 153).

Covers the train pairing/up-to-date/validation paths, the forecast
schema/dedupe/guards/fallback paths as required by task 153's plan item
7, and the pre-registered constants and no-peeking guard. No network and
no ``data/`` reads: the league and artifacts are written under
``tmp_path``.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import pandas as pd
import pytest

from drivers import (
    check_training_set,
    evaluate,
    shadow_era,
)
from drivers import predict as pred
from presentation import contract
from tests.test_contract import _minimal_artifact
from tests.test_map_scope_serving import _league
from tests.test_map_scorer import _write_arm_dir

_VERSION = "world"
_SITE_VERSION = "v1"
_AS_OF = "2027-01-10T12:00:00"
_SCHEDULED = "2027-01-11T05:00:00"
_EVENT = "VCT 2027: Pacific Stage 1"


def _write_tables(version_dir, tables):
    """Write the synthetic league's parquet tables and identities.

    Args:
        version_dir: The dataset version directory to write into.
        tables: The ``(rows_df, matches_df, maps_df, pms_df)`` tuple.

    Returns:
        Nothing.

    Raises:
        OSError: If a parquet file cannot be written.
    """
    _rows, matches_df, maps_df, pms_df = tables
    version_dir.mkdir(parents=True, exist_ok=True)
    matches_df.to_parquet(version_dir / "matches.parquet", index=False)
    maps_df.to_parquet(version_dir / "maps.parquet", index=False)
    pms_df.to_parquet(version_dir / "player_map_stats.parquet", index=False)
    ident_rows = []
    for row in matches_df.itertuples(index=False):
        for side, team, name in (
            (1, row.team1_id, row.team1_name),
            (2, row.team2_id, row.team2_name),
        ):
            ident_rows.append(
                {
                    "match_id": row.match_id,
                    "side": side,
                    "team_id": team,
                    "team_name": name,
                    "team_identity_id": team,
                }
            )
    pd.DataFrame(ident_rows).to_parquet(
        version_dir / "team_identities.parquet", index=False
    )


def _write_live_version(root, tables):
    """Write a valid live version directory with model artifacts.

    Args:
        root: The parent/output directory (``tmp_path / "data"``).
        tables: The league tables tuple.

    Returns:
        The live version directory path.

    Raises:
        OSError: If any table or artifact cannot be written.
    """
    root = Path(root)
    version_dir = root / _VERSION
    _write_tables(version_dir, tables)
    _rows, matches_df, _maps, _pms = tables
    sidecar = check_training_set.build_sidecar(
        check_training_set.current_match_ids(matches_df),
        "2026-12-24T00:00:00",
    )
    (version_dir / "training_set.json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (version_dir / "model_provenance.json").write_text(
        json.dumps(
            {
                "drivers": [],
                "git_sha": "deadbeef",
                "trained_at": "2026-12-24T00:00:00",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_arm_dir(version_dir)
    return version_dir


def _write_shadow_provenance(
    output_dir, version, shadow_dir, **overrides
):
    """Write a pairing-valid shadow_provenance.json for forecast tests.

    Args:
        output_dir: The parent directory holding the live version.
        version: The live dataset version subdirectory name.
        shadow_dir: The shadow model directory.
        **overrides: Key/value overrides applied to the provenance dict.

    Returns:
        The written provenance dict.

    Raises:
        OSError: If the directory/file cannot be written.
    """
    output_dir = Path(output_dir)
    live_dir = output_dir / version
    shadow_dir = Path(shadow_dir)
    provenance = {
        "schema": 1,
        "artifact": "shadow_provenance",
        "arm": shadow_era.ARM,
        "map_scope_policy": {"scope": "era", "discount": 0.0},
        "model_form": "m48_sep_wide",
        "live_model_version": "deadbeef",
        "live_ordinal_sha256": shadow_era._file_sha256(
            live_dir / shadow_era.ORDINAL_FILENAME
        ),
        "live_temperature_sha256": shadow_era._file_sha256(
            live_dir / shadow_era.TEMPERATURE_FILENAME
        ),
        "live_model_form_sha256": shadow_era._file_sha256(
            live_dir / shadow_era.MODEL_FORM_FILENAME
        ),
        "live_training_set_sha256": (
            shadow_era._live_training_set_sha256(output_dir, version)
        ),
        "era_config_sha256": shadow_era._era_config_sha256(),
        "shadow_ordinal_sha256": shadow_era._file_sha256(
            shadow_dir / shadow_era.ORDINAL_FILENAME
        ),
        "shadow_temperature_sha256": shadow_era._file_sha256(
            shadow_dir / shadow_era.TEMPERATURE_FILENAME
        ),
        "shadow_model_form_sha256": shadow_era._file_sha256(
            shadow_dir / shadow_era.MODEL_FORM_FILENAME
        ),
        "n_train": 10,
        "converged": True,
        "cold_start_priors_count": 0,
        "trained_at": "2026-12-24T00:00:00",
    }
    provenance.update(overrides)
    path = shadow_dir / shadow_era.PROVENANCE_FILENAME
    path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return provenance


def _setup_forecast_tree(tmp_path):
    """Build a live version plus trained shadow dir and tables.

    Args:
        tmp_path: The pytest temporary directory.

    Returns:
        A ``(output_dir, tables)`` pair.

    Raises:
        OSError: If files cannot be written.
    """
    tables = _league()
    output_dir = tmp_path / "data"
    live_dir = _write_live_version(output_dir, tables)
    shadow_dir = output_dir / shadow_era.SHADOW_DIR_NAME
    _write_arm_dir(shadow_dir, shadow_era.SHADOW_POLICY)
    _write_shadow_provenance(output_dir, _VERSION, shadow_dir)
    return output_dir, live_dir, shadow_dir, tables


def _live_prob(
    live_dir, tables, team_a, team_b, map_name, as_of, event_name
):
    """Compute one live-arm probability tuple for a fixture map.

    Args:
        live_dir: The flat live model directory.
        tables: The league tables tuple.
        team_a: Team A page id.
        team_b: Team B page id.
        map_name: The pool map name.
        as_of: The as-of timestamp string.
        event_name: The fixture event display string.

    Returns:
        The four-way probability tuple from the live model fn.

    Raises:
        Propagated from the feature/model computation.
    """
    _rows, matches_df, maps_df, pms_df = tables
    model_fn = evaluate.model_form_model_fn_from_dir(
        live_dir, pms_df
    )
    call_matches = pred._matches_with_pending_fixture(
        matches_df, team_a, team_b, "Bo3", as_of, event_name
    )
    return tuple(
        float(value)
        for value in model_fn(
            team_a,
            team_b,
            map_name,
            as_of,
            call_matches,
            maps_df,
        )
    )


def _fixture_with_per_map(
    base_fixture,
    match_id,
    scheduled_at,
    team_a,
    team_b,
    probabilities,
    map_name="Ascent",
    event=_EVENT,
):
    """Build one valid fixture dict with one logged greedy map.

    Args:
        base_fixture: A valid fixture dict to copy.
        match_id: The fixture match id.
        scheduled_at: The fixture scheduled-at ISO string.
        team_a: Team A page id.
        team_b: Team B page id.
        probabilities: The logged four-way probabilities for ``map_name``.
        map_name: The logged greedy map name.
        event: The fixture event display string.

    Returns:
        The fixture dict.

    Raises:
        KeyError: If the base fixture lacks expected keys.
    """
    fixture = copy.deepcopy(base_fixture)
    fixture["match_id"] = match_id
    fixture["event"] = event
    fixture["scheduled_at"] = scheduled_at
    fixture["team_a"]["id"] = team_a
    fixture["team_b"]["id"] = team_b
    fixture["in_home_window"] = False
    per_map = copy.deepcopy(fixture["overall"]["per_map"][0])
    per_map["map_name"] = map_name
    per_map["probabilities"] = [float(value) for value in probabilities]
    fixture["overall"]["per_map"] = [per_map]
    return fixture


def _write_predictions(
    output_dir,
    fixtures,
    *,
    as_of=_AS_OF,
    site_version=_SITE_VERSION,
):
    """Write and contract-validate a synthetic predictions.json.

    Args:
        output_dir: The parent output directory.
        fixtures: The fixture dicts to place in ``fixtures``.
        as_of: The artifact ``generated_at`` string.
        site_version: The site directory name.

    Returns:
        The validated artifact dict.

    Raises:
        jsonschema.exceptions.ValidationError: If the synthetic
            artifact is not contract-valid.
    """
    artifact = _minimal_artifact()
    artifact["generated_at"] = as_of
    artifact["dataset_version"] = _VERSION
    artifact["fixtures"] = fixtures
    if fixtures:
        keys = sorted({f["event_key"] for f in fixtures})
        events = []
        for key in keys:
            subset = [
                f for f in fixtures if f["event_key"] == key
            ]
            scheduled = [f["scheduled_at"] for f in subset]
            events.append(
                {
                    "key": key,
                    "event_id": subset[0]["event_id"],
                    "name": subset[0]["event"],
                    "kind": None,
                    "region": None,
                    "season": None,
                    "status": "upcoming",
                    "first_match_at": min(scheduled),
                    "last_match_at": max(scheduled),
                    "n_fixtures": len(subset),
                    "n_results": 0,
                }
            )
        artifact["events"] = events
    else:
        artifact["events"] = []
    artifact["home"] = {
        "window_days": 7,
        "window_start": as_of,
        "window_end": "2027-01-17T12:00:00",
        "mode": "empty",
        "match_ids": [],
    }
    contract.validate_artifact(artifact)
    site_dir = Path(output_dir) / site_version
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "predictions.json").write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return artifact


def _forecast(
    output_dir,
    *,
    max_seconds=600,
    site_version=_SITE_VERSION,
):
    """Run the forecast subcommand on a synthetic output directory.

    Args:
        output_dir: The parent output directory.
        max_seconds: The ``--max-seconds`` value.
        site_version: The site version directory argument.

    Returns:
        The subcommand return code.

    Raises:
        Propagated from :func:`drivers.shadow_era.main`.
    """
    return shadow_era.main(
        [
            "forecast",
            "--version",
            _VERSION,
            "--site-version",
            site_version,
            "--output-dir",
            str(output_dir),
            "--max-seconds",
            str(max_seconds),
        ]
    )


def _log_entries(shadow_dir):
    """Read all entries from a shadow log path.

    Args:
        shadow_dir: The shadow directory.

    Returns:
        A list of parsed entry dicts.

    Raises:
        ValueError: If a line is malformed (propagated).
    """
    path = Path(shadow_dir) / shadow_era.LOG_FILENAME
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _stub_train_model_form(monkeypatch, **variant):
    """Patch train_model_form.main with an artifact-writing stub.

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        **variant: Optional ``policy``, ``n_train``, ``converged`` and
            ``wrong_features`` knobs for the written artifacts.

    Returns:
        The recorded list of argv lists.

    Raises:
        Nothing.
    """
    calls = []

    def fake_main(argv):
        """Write variant shadow artifacts into --artifact-dir.

        Args:
            argv: The train_model_form CLI argv.

        Returns:
            ``0``.

        Raises:
            Nothing.
        """
        calls.append(list(argv))
        artifact_dir = Path(
            argv[argv.index("--artifact-dir") + 1]
        )
        policy = variant.get("policy", shadow_era.SHADOW_POLICY)
        _write_arm_dir(artifact_dir, policy)
        model_path = artifact_dir / shadow_era.ORDINAL_FILENAME
        model = json.loads(model_path.read_text(encoding="utf-8"))
        if "n_train" in variant:
            model["n_train"] = variant["n_train"]
        if "converged" in variant:
            model["converged"] = variant["converged"]
        if variant.get("wrong_features"):
            from models import _shared

            model["feature_names"] = list(_shared.FEATURE_NAMES)
            model["coefficients"] = model["coefficients"][:13]
            model["standardizer_means"] = (
                model["standardizer_means"][:13]
            )
            model["standardizer_stds"] = (
                model["standardizer_stds"][:13]
            )
        model_path.write_text(
            json.dumps(model, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(
        shadow_era.train_model_form, "main", fake_main
    )
    return calls


def _stub_splits(monkeypatch):
    """Patch drivers.splits.main with a recording no-op spy.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        The recorded list of argv lists.

    Raises:
        Nothing.
    """
    calls = []

    def fake_splits_main(argv):
        """Record the split argv and do nothing.

        Args:
            argv: The splits CLI argv.

        Returns:
            ``0``.

        Raises:
            Nothing.
        """
        calls.append(list(argv))
        return 0

    monkeypatch.setattr(
        shadow_era.splits_driver, "main", fake_splits_main
    )
    return calls


# --- train tests ----------------------------------------------------------


# Missing sidecar or a hash mismatch exits 0 and writes nothing.
def test_train_missing_sidecar_or_hash_mismatch(tmp_path, monkeypatch):
    tables = _league()
    output_dir = tmp_path / "data"
    version_dir = _write_live_version(output_dir, tables)
    train_calls = _stub_train_model_form(monkeypatch)
    split_calls = _stub_splits(monkeypatch)
    sidecar = version_dir / "training_set.json"
    sidecar.unlink()
    stale_skip = output_dir / "shadow_era_d00_train.stale"
    stale_skip.mkdir()
    (stale_skip / "dummy.txt").write_text("x", encoding="utf-8")
    rc = shadow_era.main(
        [
            "train",
            "--version",
            _VERSION,
            "--output-dir",
            str(output_dir),
        ]
    )
    assert rc == 0
    assert not (output_dir / shadow_era.SHADOW_DIR_NAME).exists()
    assert train_calls == []
    assert split_calls == []
    assert stale_skip.exists()
    assert (stale_skip / "dummy.txt").exists()
    bad = check_training_set.build_sidecar(
        ["not-a-real-match"], "2026-12-24T00:00:00"
    )
    sidecar.write_text(json.dumps(bad), encoding="utf-8")
    rc = shadow_era.main(
        [
            "train",
            "--version",
            _VERSION,
            "--output-dir",
            str(output_dir),
        ]
    )
    assert rc == 0
    assert not (output_dir / shadow_era.SHADOW_DIR_NAME).exists()
    assert train_calls == []


# A second train is a no-op when provenance matches; absent shadow
# trains via splits + train_model_form into a temp dir.
def test_train_absent_shadow_and_up_to_date_noop(
    tmp_path, monkeypatch
):
    tables = _league()
    output_dir = tmp_path / "data"
    _write_live_version(output_dir, tables)
    train_calls = _stub_train_model_form(monkeypatch)
    split_calls = _stub_splits(monkeypatch)
    rc = shadow_era.main(
        [
            "train",
            "--version",
            _VERSION,
            "--output-dir",
            str(output_dir),
        ]
    )
    assert rc == 0
    assert len(train_calls) == 1
    assert len(split_calls) == 1
    assert "--artifact-dir" in train_calls[0]
    assert "--map-scope" in train_calls[0]
    assert (
        train_calls[0][train_calls[0].index("--map-scope") + 1]
        == "era:0"
    )
    shadow_dir = output_dir / shadow_era.SHADOW_DIR_NAME
    for name in shadow_era.ARTIFACT_FILES:
        assert (shadow_dir / name).exists()
    prov_path = shadow_dir / shadow_era.PROVENANCE_FILENAME
    provenance = json.loads(prov_path.read_text(encoding="utf-8"))
    rc = shadow_era.main(
        [
            "train",
            "--version",
            _VERSION,
            "--output-dir",
            str(output_dir),
        ]
    )
    assert rc == 0
    assert len(train_calls) == 1
    assert len(split_calls) == 1
    assert json.loads(prov_path.read_text(encoding="utf-8")) == (
        provenance
    )


# Provenance is written last and carries the D8 keys.
def test_train_provenance_written_last_with_keys(
    tmp_path, monkeypatch
):
    tables = _league()
    output_dir = tmp_path / "data"
    _write_live_version(output_dir, tables)
    _stub_train_model_form(monkeypatch)
    _stub_splits(monkeypatch)
    original = shadow_era._write_json_atomic
    order = []

    def recording_write(path, obj):
        """Record the write and whether artifacts already exist.

        Args:
            path: Destination path.
            obj: JSON object to write.

        Returns:
            Nothing.

        Raises:
            Propagated from the original writer.
        """
        shadow_dir = Path(path).parent
        order.append(
            (
                Path(path).name,
                all(
                    (shadow_dir / name).exists()
                    for name in shadow_era.ARTIFACT_FILES
                ),
            )
        )
        original(path, obj)

    monkeypatch.setattr(
        shadow_era, "_write_json_atomic", recording_write
    )
    stale_train = output_dir / "shadow_era_d00_train.old"
    stale_train.mkdir()
    (stale_train / "dummy.txt").write_text("x", encoding="utf-8")
    rc = shadow_era.main(
        [
            "train",
            "--version",
            _VERSION,
            "--output-dir",
            str(output_dir),
        ]
    )
    assert rc == 0
    assert not stale_train.exists()
    assert order[-1] == (shadow_era.PROVENANCE_FILENAME, True)
    shadow_dir = output_dir / shadow_era.SHADOW_DIR_NAME
    prov = json.loads(
        (shadow_dir / shadow_era.PROVENANCE_FILENAME).read_text(
            encoding="utf-8"
        )
    )
    for key in (
        "schema",
        "artifact",
        "arm",
        "map_scope_policy",
        "model_form",
        "live_model_version",
        "live_ordinal_sha256",
        "live_temperature_sha256",
        "live_model_form_sha256",
        "live_training_set_sha256",
        "era_config_sha256",
        "shadow_ordinal_sha256",
        "shadow_temperature_sha256",
        "shadow_model_form_sha256",
        "n_train",
        "converged",
        "cold_start_priors_count",
        "trained_at",
    ):
        assert key in prov
    assert prov["schema"] == 1
    assert prov["artifact"] == "shadow_provenance"
    assert prov["arm"] == shadow_era.ARM
    assert prov["map_scope_policy"] == {
        "scope": "era",
        "discount": 0.0,
    }
    assert prov["converged"] is True
    assert prov["n_train"] == 10


# Validation failures exit 1, keep old files untouched, and remove tmp.
@pytest.mark.parametrize(
    "variant",
    [
        {"n_train": 999},
        {"converged": False},
        {"policy": None},
        {"wrong_features": True},
    ],
)
def test_train_validation_failures_keep_old_files(
    tmp_path, monkeypatch, variant
):
    tables = _league()
    output_dir = tmp_path / "data"
    _write_live_version(output_dir, tables)
    shadow_dir = output_dir / shadow_era.SHADOW_DIR_NAME
    shadow_dir.mkdir(parents=True)
    sentinel = shadow_dir / shadow_era.ORDINAL_FILENAME
    sentinel.write_text("old-ordinal", encoding="utf-8")
    _stub_train_model_form(monkeypatch, **variant)
    _stub_splits(monkeypatch)
    rc = shadow_era.main(
        [
            "train",
            "--version",
            _VERSION,
            "--output-dir",
            str(output_dir),
        ]
    )
    assert rc == 1
    assert sentinel.read_text(encoding="utf-8") == "old-ordinal"
    assert not (
        shadow_dir / shadow_era.PROVENANCE_FILENAME
    ).exists()
    leftovers = list(output_dir.glob("shadow_era_d00_train.*"))
    assert leftovers == []


# An --artifact-dir resolving to the live model directory is refused,
# both in the shadow driver and in train_model_form.main.
def test_artifact_dir_live_dir_refused(tmp_path, monkeypatch):
    from drivers import train_model_form as _tmf

    train_model_form_original_main = _tmf.main
    tables = _league()
    output_dir = tmp_path / "data"
    live_dir = _write_live_version(output_dir, tables)
    with pytest.raises(ValueError, match="live model directory"):
        shadow_era._validate_artifact_dir(
            live_dir, output_dir, _VERSION
        )
    _stub_train_model_form(monkeypatch)
    _stub_splits(monkeypatch)
    with pytest.raises(ValueError, match="live model directory"):
        shadow_era.main(
            [
                "train",
                "--version",
                _VERSION,
                "--output-dir",
                str(output_dir),
                "--shadow-dir",
                str(live_dir),
            ]
        )
    from drivers import train_model_form as tmf

    tmf.main = train_model_form_original_main

    def fake_load(*args, **kwargs):
        """Return an empty frame for any loader call.

        Args:
            *args: Unused loader args.
            **kwargs: Unused loader kwargs.

        Returns:
            An empty DataFrame.

        Raises:
            Nothing.
        """
        return pd.DataFrame()

    for name in (
        "load_feature_matches_table",
        "load_maps_table",
        "load_labels_table",
        "load_splits_table",
        "load_player_map_stats_table",
    ):
        monkeypatch.setattr(evaluate, name, fake_load)
    monkeypatch.setattr(
        tmf, "fit_model_form", lambda *args, **kwargs: None
    )
    with pytest.raises(ValueError, match="live model directory"):
        tmf.main(
            [
                "--version",
                _VERSION,
                "--output-dir",
                str(output_dir),
                "--artifact-dir",
                str(live_dir),
            ]
        )


# --- forecast tests -------------------------------------------------------


# Zero fixtures is a no-op and creates no log file.
def test_forecast_zero_fixtures_no_file(tmp_path, caplog):
    output_dir, _live, shadow_dir, _tables = (
        _setup_forecast_tree(tmp_path)
    )
    _write_predictions(output_dir, [])
    caplog.set_level(logging.INFO)
    rc = _forecast(output_dir)
    assert rc == 0
    assert not (shadow_dir / shadow_era.LOG_FILENAME).exists()
    assert "zero fixtures" in caplog.text


# Absent or stale provenance appends nothing and exits 0.
def test_forecast_absent_or_stale_provenance(tmp_path, caplog):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    fixture = _fixture_with_per_map(
        _minimal_artifact()["fixtures"][0],
        "8001",
        _SCHEDULED,
        "A",
        "B",
        probs,
    )
    _write_predictions(output_dir, [fixture])
    prov_path = shadow_dir / shadow_era.PROVENANCE_FILENAME
    prov_text = prov_path.read_text(encoding="utf-8")
    prov_path.unlink()
    caplog.set_level(logging.WARNING)
    assert _forecast(output_dir) == 0
    assert not (shadow_dir / shadow_era.LOG_FILENAME).exists()
    assert "stale/absent" in caplog.text
    prov_path.write_text(prov_text, encoding="utf-8")
    (live_dir / shadow_era.ORDINAL_FILENAME).write_text(
        "{}\n", encoding="utf-8"
    )
    caplog.clear()
    assert _forecast(output_dir) == 0
    assert not (shadow_dir / shadow_era.LOG_FILENAME).exists()
    assert "stale/absent" in caplog.text


# Entry schema and sorted keys, logged_at == as_of, pool, slots and
# content hash are as specified.
def test_forecast_entry_schema_and_sorted_keys(tmp_path):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    fixture = _fixture_with_per_map(
        _minimal_artifact()["fixtures"][0],
        "8001",
        _SCHEDULED,
        "A",
        "B",
        probs,
    )
    _write_predictions(output_dir, [fixture])
    assert _forecast(output_dir) == 0
    raw_lines = (
        (shadow_dir / shadow_era.LOG_FILENAME)
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(raw_lines) == 1
    entry = json.loads(raw_lines[0])
    assert raw_lines[0] == json.dumps(
        entry, sort_keys=True, ensure_ascii=False
    )
    assert entry["log_schema"] == 1
    assert entry["kind"] == "shadow_era_d00"
    assert entry["match_id"] == "8001"
    assert entry["event"] == _EVENT
    assert entry["scheduled_at"] == _SCHEDULED
    assert entry["team_a_id"] == "A"
    assert entry["team_b_id"] == "B"
    assert entry["best_of"] == "Bo3"
    assert entry["as_of"] == _AS_OF
    assert entry["logged_at"] == _AS_OF
    assert entry["as_of_era"]["name"] == "2027-kickoff-pearl"
    assert entry["scheduled_era"]["name"] == "2027-kickoff-pearl"
    assert entry["dataset_version"] == _VERSION
    assert entry["live_model_version"] == "deadbeef"
    prov_path = shadow_dir / shadow_era.PROVENANCE_FILENAME
    assert entry["shadow_provenance_sha256"] == (
        shadow_era._file_sha256(prov_path)
    )
    assert entry["era_config_sha256"] == (
        shadow_era._era_config_sha256()
    )
    assert entry["cold_start_priors_used"] is False
    expected_pool = list(
        shadow_era._load_era_config()
        .era_as_of(
            shadow_era.datetime.fromisoformat(_SCHEDULED)
        )
        .map_pool
    )
    assert entry["pool"] == expected_pool
    assert entry["live_parity"]["mismatched"] == 0
    assert entry["live_parity"]["checked"] == 1
    for arm in ("live", "era_d00"):
        assert list(entry["arms"][arm].keys()) == sorted(
            expected_pool
        )
        for probs_map in entry["arms"][arm].values():
            assert len(probs_map) == 4
    assert entry["arms"]["live"]["Ascent"] == [
        float(x) for x in probs
    ]
    recomputed = shadow_era._shadow_content_hash(entry)
    assert entry["content_hash"] == recomputed
    assert len(entry["content_hash"]) == 64


# Tampering with predictions.json flags a live parity mismatch.
def test_forecast_live_parity_mismatch_flagged(
    tmp_path, caplog
):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    tampered = list(probs)
    tampered[0] = tampered[0] + 0.01
    fixture = _fixture_with_per_map(
        _minimal_artifact()["fixtures"][0],
        "8001",
        _SCHEDULED,
        "A",
        "B",
        tampered,
    )
    _write_predictions(output_dir, [fixture])
    caplog.set_level(logging.WARNING)
    assert _forecast(output_dir) == 0
    assert "live parity mismatch" in caplog.text
    entry = _log_entries(shadow_dir)[0]
    assert entry["live_parity"] == {"checked": 1, "mismatched": 1}


# A ConfigError fixture is skipped while the others are written.
def test_forecast_config_error_skips_one_fixture(
    tmp_path, monkeypatch
):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    base = _minimal_artifact()["fixtures"][0]
    fixture_ok = _fixture_with_per_map(
        base, "8001", _SCHEDULED, "A", "B", probs
    )
    fixture_gap = _fixture_with_per_map(
        base,
        "8002",
        "2026-06-15T05:00:00",
        "A",
        "B",
        probs,
    )
    _write_predictions(output_dir, [fixture_ok, fixture_gap])
    from datetime import date

    from utils.config import Config, Era

    eras = (
        Era("e0", date(2026, 1, 1), date(2026, 6, 1), ("Ascent",)),
        Era("e1", date(2026, 7, 1), None, ("Ascent",)),
    )
    custom = Config(
        region="emea",
        eras=eras,
        active_era=eras[-1],
        event_urls=("https://www.vlr.gg/event/matches/1/x/",),
    )
    monkeypatch.setattr(
        shadow_era, "_load_era_config", lambda: custom
    )
    assert _forecast(output_dir) == 0
    entries = _log_entries(shadow_dir)
    assert [entry["match_id"] for entry in entries] == ["8001"]


# A per-fixture ValueError skips only that fixture.
def test_forecast_per_fixture_valueerror_skips_one(
    tmp_path, monkeypatch
):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs_a = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    probs_c = _live_prob(
        live_dir, tables, "C", "D", "Ascent", _AS_OF, _EVENT
    )
    base = _minimal_artifact()["fixtures"][0]
    fixture_a = _fixture_with_per_map(
        base, "8001", _SCHEDULED, "A", "B", probs_a
    )
    fixture_c = _fixture_with_per_map(
        base, "8002", "2027-01-11T06:00:00", "C", "D", probs_c
    )
    _write_predictions(output_dir, [fixture_a, fixture_c])
    real_build = shadow_era._build_scorer

    def wrapped_build(*args, **kwargs):
        """Return the real scorer wrapped to fail on team C.

        Args:
            *args: Forwarded to ``_build_scorer``.
            **kwargs: Forwarded to ``_build_scorer``.

        Returns:
            A scorer raising ValueError when team_a == "C".

        Raises:
            Propagated from ``_build_scorer``.
        """
        scorer, used = real_build(*args, **kwargs)

        def failing_scorer(
            team_a, team_b, best_of, map_names, as_of, *,
            event_name=None,
        ):
            """Fail for team C, otherwise delegate to the real scorer.

            Args:
                team_a: Queried team A page id.
                team_b: Queried team B page id.
                best_of: Series length string.
                map_names: Pool map names.
                as_of: As-of cutoff.
                event_name: Optional event name.

            Returns:
                The real scorer's result.

            Raises:
                ValueError: When ``team_a == "C"``.
            """
            if team_a == "C":
                raise ValueError("boom")
            return scorer(
                team_a,
                team_b,
                best_of,
                map_names,
                as_of,
                event_name=event_name,
            )

        return failing_scorer, used

    monkeypatch.setattr(shadow_era, "_build_scorer", wrapped_build)
    assert _forecast(output_dir) == 0
    entries = _log_entries(shadow_dir)
    assert [entry["match_id"] for entry in entries] == ["8001"]


# --max-seconds 0 stops after the first fixture.
def test_forecast_max_seconds_zero_stops_after_first(
    tmp_path,
):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs_a = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    probs_c = _live_prob(
        live_dir, tables, "C", "D", "Ascent", _AS_OF, _EVENT
    )
    base = _minimal_artifact()["fixtures"][0]
    fixture_a = _fixture_with_per_map(
        base, "8001", _SCHEDULED, "A", "B", probs_a
    )
    fixture_c = _fixture_with_per_map(
        base, "8002", "2027-01-11T06:00:00", "C", "D", probs_c
    )
    _write_predictions(output_dir, [fixture_a, fixture_c])
    assert _forecast(output_dir, max_seconds=0) == 0
    entries = _log_entries(shadow_dir)
    assert [entry["match_id"] for entry in entries] == ["8001"]


# Rerun appends nothing and leaves the log mtime unchanged.
def test_forecast_dedupe_rerun_untouched(tmp_path):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    fixture = _fixture_with_per_map(
        _minimal_artifact()["fixtures"][0],
        "8001",
        _SCHEDULED,
        "A",
        "B",
        probs,
    )
    _write_predictions(output_dir, [fixture])
    assert _forecast(output_dir) == 0
    log_path = shadow_dir / shadow_era.LOG_FILENAME
    text_before = log_path.read_text(encoding="utf-8")
    mtime_before = log_path.stat().st_mtime_ns
    assert _forecast(output_dir) == 0
    assert log_path.read_text(encoding="utf-8") == text_before
    assert log_path.stat().st_mtime_ns == mtime_before


# A probability change of 1e-15 does not append, 1e-9 does, and the
# old bytes remain a prefix.
def test_forecast_content_hash_rounding_and_append_only(
    tmp_path, monkeypatch
):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    fixture = _fixture_with_per_map(
        _minimal_artifact()["fixtures"][0],
        "8001",
        _SCHEDULED,
        "A",
        "B",
        probs,
    )
    _write_predictions(output_dir, [fixture])
    assert _forecast(output_dir) == 0
    log_path = shadow_dir / shadow_era.LOG_FILENAME
    text_before = log_path.read_text(encoding="utf-8")
    real_build = shadow_era._build_scorer

    def build_with_delta(delta):
        """Return a scorer wrapper adding delta to the era arm.

        Args:
            delta: The probability perturbation to apply.

        Returns:
            A replacement for ``_build_scorer``.

        Raises:
            Nothing.
        """
        def wrapped(*args, **kwargs):
            """Wrap the real scorer with the era-arm perturbation.

            Args:
                *args: Forwarded to ``_build_scorer``.
                **kwargs: Forwarded to ``_build_scorer``.

            Returns:
                A ``(scorer, used)`` pair.

            Raises:
                Propagated from ``_build_scorer``.
            """
            scorer, used = real_build(*args, **kwargs)

            def perturbed(
                team_a, team_b, best_of, map_names, as_of, *,
                event_name=None,
            ):
                """Perturb the era arm probabilities by delta.

                Args:
                    team_a: Queried team A page id.
                    team_b: Queried team B page id.
                    best_of: Series length string.
                    map_names: Pool map names.
                    as_of: As-of cutoff.
                    event_name: Optional event name.

                Returns:
                    The real scorer result with one era-arm probability
                    nudged by delta.

                Raises:
                    Propagated from the real scorer.
                """
                result = scorer(
                    team_a,
                    team_b,
                    best_of,
                    map_names,
                    as_of,
                    event_name=event_name,
                )
                adjusted = {}
                for arm, rows in result.items():
                    if arm != shadow_era.ARM:
                        adjusted[arm] = rows
                        continue
                    new_rows = []
                    for map_name, p in rows:
                        pnew = list(p)
                        pnew[0] = pnew[0] + delta
                        pnew[-1] = pnew[-1] - delta
                        new_rows.append((map_name, tuple(pnew)))
                    adjusted[arm] = tuple(new_rows)
                return adjusted

            return perturbed, used

        return wrapped

    monkeypatch.setattr(
        shadow_era, "_build_scorer", build_with_delta(1e-15)
    )
    assert _forecast(output_dir) == 0
    assert log_path.read_text(encoding="utf-8") == text_before
    monkeypatch.setattr(
        shadow_era, "_build_scorer", build_with_delta(1e-9)
    )
    assert _forecast(output_dir) == 0
    text_after = log_path.read_text(encoding="utf-8")
    assert text_after.startswith(text_before)
    assert len(_log_entries(shadow_dir)) == 2


# A malformed existing line raises, naming its line number.
def test_forecast_malformed_log_line_raises(tmp_path):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    fixture = _fixture_with_per_map(
        _minimal_artifact()["fixtures"][0],
        "8001",
        _SCHEDULED,
        "A",
        "B",
        probs,
    )
    _write_predictions(output_dir, [fixture])
    log_path = shadow_dir / shadow_era.LOG_FILENAME
    log_path.write_text("{}\nnot json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        _forecast(output_dir)


# The cold-start priors fallback sets cold_start_priors_used false.
def test_forecast_cold_start_fallback_sets_false(
    tmp_path, monkeypatch, caplog
):
    output_dir, live_dir, shadow_dir, tables = (
        _setup_forecast_tree(tmp_path)
    )
    probs = _live_prob(
        live_dir, tables, "A", "B", "Ascent", _AS_OF, _EVENT
    )
    fixture = _fixture_with_per_map(
        _minimal_artifact()["fixtures"][0],
        "8001",
        _SCHEDULED,
        "A",
        "B",
        probs,
    )
    _write_predictions(output_dir, [fixture])
    monkeypatch.setattr(
        shadow_era.export_predictions,
        "predictor_inputs",
        lambda output_dir, version: (None, {"A": 1600.0}),
    )
    real_make = shadow_era.predict.make_map_scorer
    seen = []

    def make_with_prior_failure(
        output_dir, version, model_dirs, **kwargs
    ):
        """Raise when priors are passed, else delegate.

        Args:
            output_dir: Parent output directory.
            version: Dataset version.
            model_dirs: Arm directory mapping.
            **kwargs: Extra make_map_scorer kwargs.

        Returns:
            The real scorer when no priors are passed.

        Raises:
            ValueError: When ``cold_start_priors`` is present.
        """
        seen.append(sorted(kwargs))
        if "cold_start_priors" in kwargs:
            raise ValueError("priors rejected")
        return real_make(
            output_dir, version, model_dirs, **kwargs
        )

    monkeypatch.setattr(
        shadow_era.predict,
        "make_map_scorer",
        make_with_prior_failure,
    )
    caplog.set_level(logging.WARNING)
    assert _forecast(output_dir) == 0
    assert "reconstructing without priors" in caplog.text
    assert len(seen) == 2
    entries = _log_entries(shadow_dir)
    assert entries[0]["cold_start_priors_used"] is False


# --- constants / no-peeking guard ----------------------------------------


# SHADOW_POLICY equals MAP_SCOPE_GRID["era_d00"].
def test_shadow_policy_equals_grid_entry():
    from drivers.tune_temporal_policy import MAP_SCOPE_GRID

    assert shadow_era.SHADOW_POLICY == dict(MAP_SCOPE_GRID)["era_d00"]
    assert shadow_era.ARM == "era_d00"


# PREREGISTERED_READ pins every pre-registered section 4 value.
def test_preregistered_read_values():
    read = shadow_era.PREREGISTERED_READ
    assert read["written"] == "2026-12-24"
    assert read["arms"] == ("live", "era_d00")
    assert read["delta"] == "mean(era_d00) - mean(live)"
    assert read["primary_metric"] == "map_log_loss"
    assert read["secondary_metric"] == "map_rps"
    bootstrap = read["bootstrap"]
    assert bootstrap["paired"] is True
    assert bootstrap["unit"] == "match"
    assert bootstrap["draws"] == 10000
    assert bootstrap["seed"] == 2027
    assert bootstrap["interval"] == "percentile"
    assert bootstrap["confidence_level"] == 95.0
    look1 = read["looks"]["look1"]
    assert look1["cutoff"] == "2027-04-01T00:00:00"
    assert look1["read_on_or_after"] == "2027-04-08"
    assert look1["min_units"] == 150
    assert look1["percentile"] == 99.8
    assert look1["early_pass"] == {
        "delta_ll_lt": 0.0,
        "delta_ll_percentile_lt": 0.0,
        "delta_rps_le": 0.0,
    }
    look2 = read["looks"]["look2"]
    assert look2["cutoff"] == "2027-09-01T00:00:00"
    assert look2["read_on_or_after"] == "2027-09-08"
    assert look2["pass"] == {
        "H1": {
            "delta_ll_lt": 0.0,
            "delta_ll_ci95_high_lt": 0.0,
        },
        "H2": {"delta_rps_le": 0.0},
    }
    gates = read["validity_gates"]
    assert gates["era_rule_exclusion_max_fraction"] == 0.10
    assert gates["parity_mismatch_max_fraction"] == 0.01
    assert read["overall_one_sided_alpha"] == 0.026


# The driver module never imports utils.scoring or region_splits loss
# helpers (no-peeking guard), and never writes GITHUB_OUTPUT.
def test_no_peeking_guard_and_no_github_output():
    source = Path(shadow_era.__file__).read_text(encoding="utf-8")
    assert "utils.scoring" not in source
    assert "region_splits" not in source
    assert "map_row_losses" not in source
    assert "GITHUB_OUTPUT" not in source.replace(
        "never writes ``GITHUB_OUTPUT``", ""
    )


# The stale-temp sweep removes only real prefixed directories.
def test_remove_stale_train_dirs_only_real_prefixed_dirs(tmp_path):
    parent = tmp_path / "p"
    parent.mkdir()
    abc = parent / "shadow_era_d00_train.abc"
    (abc / "nested").mkdir(parents=True)
    (abc / "nested" / "file.txt").write_text("x", encoding="utf-8")
    (parent / "shadow_era_d00_train.def").mkdir()
    (parent / "shadow_era_d00_train.txt").write_text(
        "keep", encoding="utf-8"
    )
    shadow = parent / "shadow_era_d00"
    shadow.mkdir()
    (shadow / "file.txt").write_text("keep", encoding="utf-8")
    other = parent / "other"
    other.mkdir()
    (other / "file.txt").write_text("keep", encoding="utf-8")
    symlink_made = False
    try:
        link = parent / "shadow_era_d00_train.lnk"
        link.symlink_to(other, target_is_directory=True)
        symlink_made = True
    except (OSError, NotImplementedError):
        pass
    removed = shadow_era._remove_stale_train_dirs(parent)
    assert removed == 2
    assert not abc.exists()
    assert not (parent / "shadow_era_d00_train.def").exists()
    assert (parent / "shadow_era_d00_train.txt").exists()
    assert (shadow / "file.txt").exists()
    assert (other / "file.txt").exists()
    if symlink_made:
        link = parent / "shadow_era_d00_train.lnk"
        assert link.is_symlink()
        assert (link / "file.txt").exists()
    missing = tmp_path / "missing"
    assert shadow_era._remove_stale_train_dirs(missing) == 0
