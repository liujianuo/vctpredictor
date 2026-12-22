"""Tests for the P39b/P41a/P43/P44 rebrand_artifact driver (v7)."""

import copy
import json
from pathlib import Path

import pytest

from drivers import rebrand_artifact
from presentation import contract, levels, metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "export_golden_artifact.json"


def _write_json(path, obj):
    """Write ``obj`` to ``path`` as repo-style JSON.

    Args:
        path: The destination path.
        obj: The JSON-serializable object to write.

    Returns:
        None.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _strip_v7_display(artifact, version=6):
    """Strip the v7 display-only level fields from an artifact.

    Args:
        artifact: The artifact dict to strip.
        version: The ``contract_version`` to set on the result (6 for a
            v6-shaped input).

    Returns:
        A deep copy with ``display_levels`` removed, each fixture's
        ``data_backing``/``veto_impact`` removed, each non-null
        result forecast's ``data_backing``/``veto_impact`` removed, and
        ``contract_version`` set to ``version``.

    Raises:
        Nothing.
    """
    stripped = copy.deepcopy(artifact)
    stripped.pop("display_levels", None)
    stripped["contract_version"] = version
    for record in stripped["fixtures"]:
        for key in ("data_backing", "veto_impact"):
            record.pop(key, None)
    for record in stripped["results"]:
        forecast = record.get("forecast")
        if forecast is not None:
            for key in ("data_backing", "veto_impact"):
                forecast.pop(key, None)
    return stripped


def _strip_v6_display(artifact, version=5):
    """Strip the v6 and v7 display-only fields from an artifact.

    Args:
        artifact: The artifact dict to strip.
        version: The ``contract_version`` to set on the result (5 for a
            v5-shaped input).

    Returns:
        A deep copy with the v7 display keys removed (via
        :func:`_strip_v7_display`), ``events``/``home`` removed, each
        record's ``event_id``/``event_key`` (and fixture
        ``in_home_window``) removed, and ``contract_version`` set to
        ``version``.

    Raises:
        Nothing.
    """
    stripped = _strip_v7_display(artifact, version=version)
    stripped.pop("events", None)
    stripped.pop("home", None)
    for record in stripped["fixtures"]:
        for key in ("event_id", "event_key", "in_home_window"):
            record.pop(key, None)
    for record in stripped["results"]:
        for key in ("event_id", "event_key"):
            record.pop(key, None)
    return stripped


def _write_v7_tables(tables_dir):
    """Write tiny matches/maps tables under ``tables_dir/v1``.

    Without ``team_identities.parquet`` the history lookup falls back to
    raw page ids. One completed match with one finished map gives both
    query teams ``(1, 1)`` before every artifact cutoff.

    Args:
        tables_dir: The ``--tables-dir`` parent directory.

    Returns:
        None.

    Raises:
        OSError: If a parquet file cannot be written.
    """
    import pandas as pd

    version_dir = tables_dir / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "match_id": "hist-0",
                "date": "2026-01-01",
                "status": "completed",
                "team1_id": "A",
                "team2_id": "B",
            }
        ]
    ).to_parquet(version_dir / "matches.parquet", index=False)
    pd.DataFrame(
        [
            {
                "match_id": "hist-0",
                "map_index": 0,
                "map_name": "Ascent",
                "winner": "A",
            }
        ]
    ).to_parquet(version_dir / "maps.parquet", index=False)


def _strip_identity(artifact):
    """Reduce every team in an artifact to its two-key shape.

    Args:
        artifact: The artifact dict to strip.

    Returns:
        A deep copy with every ``team_a``/``team_b`` reduced to
        ``{"id", "name"}``.

    Raises:
        Nothing.
    """
    stripped = copy.deepcopy(artifact)
    for section in ("fixtures", "results"):
        for record in stripped[section]:
            for side in ("team_a", "team_b"):
                team = record[side]
                record[side] = {"id": team["id"], "name": team["name"]}
    return stripped


def _v5_shaped_artifact():
    """Build a v5-shaped copy of the golden artifact (no v6 keys).

    Args:
        Nothing.

    Returns:
        A deep-copied artifact dict with ``contract_version`` 5 and the
        v6 ``events``/``home``/record event/home keys removed; team
        identity is left in place so the identity pass reproduces it.

    Raises:
        Nothing (the committed golden file is readable JSON).
    """
    artifact = json.loads(GOLDEN.read_text(encoding="utf-8"))
    return _strip_v6_display(artifact, version=5)


def _v6_shaped_artifact():
    """Build a v6-shaped copy of the golden artifact (no v7 keys).

    Args:
        Nothing.

    Returns:
        A deep-copied artifact dict with ``contract_version`` 6 and the
        v7 ``display_levels`` and per-record display keys removed.

    Raises:
        Nothing (the committed golden file is readable JSON).
    """
    artifact = json.loads(GOLDEN.read_text(encoding="utf-8"))
    return _strip_v7_display(artifact, version=6)


def _write_golden_registry(tmp_path):
    """Write the tracked-events registry that resolves Golden Event 1.

    Args:
        tmp_path: The pytest tmp dir.

    Returns:
        The registry path.

    Raises:
        OSError: If the file cannot be written.
    """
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
    return registry_path


def _golden_identity_inputs(tmp_path):
    """Write branding inputs that reproduce the golden team identities.

    Args:
        tmp_path: The pytest tmp dir.

    Returns:
        A tuple ``(branding_path, overrides_path, logo_root)`` whose
        branding pass reproduces the golden artifact's team identity
        (logos stay null because the logo root has no files).

    Raises:
        OSError: If a file cannot be written.
    """
    branding_path = tmp_path / "v1" / "team_branding.json"
    _write_json(
        branding_path,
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
    logo_root = tmp_path / "public"
    logo_root.mkdir(exist_ok=True)
    return branding_path, overrides_path, logo_root


def test_rebrand_v5_artifact_only_changes_display_fields_and_version(
    tmp_path,
):
    # Rebranding a v5-shaped golden artifact yields a valid v6 artifact
    # whose only differences are the new display-only keys and
    # contract_version; the home window uses the artifact's own
    # generated_at.
    old = _v5_shaped_artifact()
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", old)
    _branding_path, overrides, logo_root = _golden_identity_inputs(
        tmp_path
    )
    registry = tmp_path / "no_such_tracked_events.json"
    code = rebrand_artifact.main(
        [
            "--output-dir", str(tmp_path),
            "--site-version", "v1",
            "--tables-dir", str(tmp_path / "missing_tables"),
            "--branding-overrides", str(overrides),
            "--logo-root", str(logo_root),
            "--tracked-events", str(registry),
        ]
    )
    assert code == 0
    new = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(new) is None
    assert new["contract_version"] == contract.CONTRACT_VERSION == 7
    assert new["fixtures"][0]["data_backing"] is None
    assert all(
        record["forecast"]["data_backing"] is None
        for record in new["results"]
        if record["forecast"] is not None
    )
    assert new["home"]["window_start"] == new["generated_at"]
    assert new["home"]["mode"] == "next"
    assert new["home"]["match_ids"] == ["9001", "9002"]
    assert len(new["events"]) == 3
    assert _strip_v6_display(new, version=5) == old
    for section in ("fixtures", "results"):
        for record in new[section]:
            for side in ("team_a", "team_b"):
                team = record[side]
                assert set(team) == {"id", "name", "tag", "logo", "color"}
                assert team["color"] is not None


def test_rebrand_is_byte_identical_on_second_run(tmp_path):
    # A second rebrand run over its own output produces identical bytes.
    version_dir = tmp_path / "v1"
    _write_json(
        version_dir / "predictions.json", _v5_shaped_artifact()
    )
    _branding_path, overrides, logo_root = _golden_identity_inputs(
        tmp_path
    )
    argv = [
        "--output-dir", str(tmp_path),
        "--site-version", "v1",
        "--tables-dir", str(tmp_path / "missing_tables"),
        "--branding-overrides", str(overrides),
        "--logo-root", str(logo_root),
        "--tracked-events", str(tmp_path / "missing_registry.json"),
    ]
    assert rebrand_artifact.main(argv) == 0
    first = (version_dir / "predictions.json").read_bytes()
    assert rebrand_artifact.main(argv) == 0
    second = (version_dir / "predictions.json").read_bytes()
    assert second == first


def test_rebrand_missing_predictions_raises(tmp_path):
    # A missing predictions.json propagates FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        rebrand_artifact.main(
            [
                "--output-dir", str(tmp_path),
                "--site-version", "v1",
                "--branding-overrides", str(tmp_path / "none.json"),
                "--logo-root", str(tmp_path),
                "--tracked-events", str(tmp_path / "none.json"),
            ]
        )


def test_rebrand_non_object_top_level_raises_value_error(tmp_path):
    # A non-object JSON top level raises ValueError.
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", ["not", "an", "object"])
    with pytest.raises(ValueError, match="JSON object"):
        rebrand_artifact.main(
            [
                "--output-dir", str(tmp_path),
                "--site-version", "v1",
                "--branding-overrides", str(tmp_path / "none.json"),
                "--logo-root", str(tmp_path),
                "--tracked-events", str(tmp_path / "none.json"),
            ]
        )


def test_rebrand_uses_tmp_logo_root_and_branding_file(tmp_path):
    # A digit-id team with a tmp branding entry and tmp logo file gets
    # the /logos/<id>.png path; without the file it stays null.
    artifact = _strip_identity(_v5_shaped_artifact())
    record = artifact["fixtures"][0]
    record["team_a"] = {"id": "123", "name": "Team A"}
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", artifact)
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
    logo_dir = logo_root / "logos"
    logo_dir.mkdir(parents=True)
    (logo_dir / "123.png").write_bytes(b"png")
    overrides = tmp_path / "none.json"
    argv = [
        "--output-dir", str(tmp_path),
        "--site-version", "v1",
        "--tables-dir", str(tmp_path / "none_tables"),
        "--branding-overrides", str(overrides),
        "--logo-root", str(logo_root),
        "--tracked-events", str(tmp_path / "none.json"),
    ]
    assert rebrand_artifact.main(argv) == 0
    new = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    team_a = new["fixtures"][0]["team_a"]
    assert team_a["tag"] == "ONE"
    assert team_a["logo"] == "/logos/123.png"
    assert team_a["color"] is not None


def test_rebrand_parse_args_defaults():
    # parse_args defaults: data, v1, repo overrides, web/public and
    # repo tracked_events.json.
    args = rebrand_artifact.parse_args([])
    assert args.output_dir == "data"
    assert args.site_version == "v1"
    assert args.tables_dir == "data"
    assert args.branding_overrides == str(
        REPO_ROOT / "team_branding_overrides.json"
    )
    assert args.logo_root == str(REPO_ROOT / "web" / "public")
    assert args.tracked_events == str(REPO_ROOT / "tracked_events.json")
    assert args.metrics is False


def test_rebrand_parse_args_metrics_flag_sets_true():
    # --metrics sets the metrics flag to True.
    args = rebrand_artifact.parse_args(["--metrics"])
    assert args.metrics is True


def test_rebrand_v6_artifact_derives_v7_levels(tmp_path):
    # Rebranding a v6-shaped artifact with tmp tables yields a valid v7
    # artifact whose only differences are the v7 keys and
    # contract_version.
    old = _v6_shaped_artifact()
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", old)
    _branding_path, overrides, logo_root = _golden_identity_inputs(
        tmp_path
    )
    tables_dir = tmp_path / "tables"
    _write_v7_tables(tables_dir)
    registry = _write_golden_registry(tmp_path)
    argv = [
        "--output-dir", str(tmp_path),
        "--site-version", "v1",
        "--tables-dir", str(tables_dir),
        "--branding-overrides", str(overrides),
        "--logo-root", str(logo_root),
        "--tracked-events", str(registry),
    ]
    assert rebrand_artifact.main(argv) == 0
    new = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(new) is None
    assert new["contract_version"] == contract.CONTRACT_VERSION == 7
    assert new["display_levels"] == levels.display_levels()
    assert _strip_v7_display(new, version=6) == old
    for fixture in new["fixtures"]:
        assert fixture["data_backing"] == {
            "level": "limited",
            "team_a": {
                "matches": 1, "maps": 1, "cold_start": False,
            },
            "team_b": {
                "matches": 1, "maps": 1, "cold_start": False,
            },
            "cold_start": False,
        }
        assert fixture["veto_impact"] == "high"
    for record in new["results"]:
        if record["forecast"] is not None:
            assert record["forecast"]["data_backing"]["level"] == (
                "limited"
            )
            assert record["forecast"]["veto_impact"] == "high"


def test_rebrand_second_run_with_levels_is_byte_identical(tmp_path):
    # Regenerating v7 levels and running again is byte-identical.
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", _v6_shaped_artifact())
    _branding_path, overrides, logo_root = _golden_identity_inputs(
        tmp_path
    )
    tables_dir = tmp_path / "tables"
    _write_v7_tables(tables_dir)
    registry = _write_golden_registry(tmp_path)
    argv = [
        "--output-dir", str(tmp_path),
        "--site-version", "v1",
        "--tables-dir", str(tables_dir),
        "--branding-overrides", str(overrides),
        "--logo-root", str(logo_root),
        "--tracked-events", str(registry),
    ]
    assert rebrand_artifact.main(argv) == 0
    first = (version_dir / "predictions.json").read_bytes()
    assert rebrand_artifact.main(argv) == 0
    second = (version_dir / "predictions.json").read_bytes()
    assert second == first


def test_rebrand_missing_tables_dir_ships_null_backing(tmp_path):
    # A missing --tables-dir path still succeeds and ships null
    # data_backing while still deriving veto_impact and display_levels.
    version_dir = tmp_path / "v1"
    _write_json(
        version_dir / "predictions.json", _v6_shaped_artifact()
    )
    _branding_path, overrides, logo_root = _golden_identity_inputs(
        tmp_path
    )
    code = rebrand_artifact.main(
        [
            "--output-dir", str(tmp_path),
            "--site-version", "v1",
            "--tables-dir", str(tmp_path / "does_not_exist"),
            "--branding-overrides", str(overrides),
            "--logo-root", str(logo_root),
            "--tracked-events", str(tmp_path / "missing_registry.json"),
        ]
    )
    assert code == 0
    new = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(new) is None
    assert new["display_levels"] == levels.display_levels()
    assert all(
        fixture["data_backing"] is None
        for fixture in new["fixtures"]
    )
    assert all(
        record["forecast"]["data_backing"] is None
        for record in new["results"]
        if record["forecast"] is not None
    )
    assert all(
        fixture["veto_impact"] == "high"
        for fixture in new["fixtures"]
    )


# --------------------------------------------------------------------------
# Opt-in --metrics flag (task 133 D11)
# --------------------------------------------------------------------------


def _valid_metrics_summary(model_form=None):
    """Return a minimal, shape-valid metrics summary dict.

    Args:
        model_form: When given, the optional ``map_model_form`` value to
            include; ``None`` leaves the key absent.

    Returns:
        A dict matching
        :func:`presentation.metrics.validate_metrics_summary`.

    Raises:
        Nothing.
    """
    summary = {
        "schema_version": 1,
        "dataset_version": "v1",
        "model_version": "abc1234",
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
    if model_form is not None:
        summary["map_model_form"] = model_form
    return summary


def _write_tables_metrics(tables_dir, summary, sidecar_name=None):
    """Write a metrics summary (and optional sidecar) under tables_dir/v1.

    Args:
        tables_dir: The ``--tables-dir`` parent directory.
        summary: The summary dict to write as ``metrics_summary.json``.
        sidecar_name: When given, write a minimal valid
            ``model_form.json`` carrying this ``model_form.name``;
            ``None`` writes no sidecar.

    Returns:
        Nothing.

    Raises:
        OSError: If a file cannot be written.
    """
    version_dir = tables_dir / "v1"
    _write_json(version_dir / "metrics_summary.json", summary)
    if sidecar_name is not None:
        _write_json(
            version_dir / "model_form.json",
            {
                "artifact": "model_form",
                "schema": 1,
                "feature_names": [],
                "region_spec": {},
                "model_form": {"name": sidecar_name},
            },
        )


def _golden_rebrand_argv(tmp_path, tables_dir, extra=()):
    """Build a rebrand argv reproducing the golden team identity.

    Args:
        tmp_path: The pytest tmp dir (also holds the written branding
            inputs from :func:`_golden_identity_inputs`).
        tables_dir: The ``--tables-dir`` value to pass.
        extra: Extra CLI flags appended at the end.

    Returns:
        The argv list for :func:`rebrand_artifact.main`.

    Raises:
        OSError: If the branding input files cannot be written.
    """
    _branding_path, overrides, logo_root = _golden_identity_inputs(
        tmp_path
    )
    return [
        "--output-dir",
        str(tmp_path),
        "--site-version",
        "v1",
        "--tables-dir",
        str(tables_dir),
        "--branding-overrides",
        str(overrides),
        "--logo-root",
        str(logo_root),
        "--tracked-events",
        str(tmp_path / "missing_registry.json"),
        *extra,
    ]


def test_rebrand_without_metrics_flag_leaves_metrics_untouched(tmp_path):
    # Without --metrics the artifact's metrics block is not touched and
    # the sidecar/form check does not run, even when they would differ.
    old = _v5_shaped_artifact()
    existing = _valid_metrics_summary()
    old["metrics"] = existing
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", old)
    tables_dir = tmp_path / "tables"
    _write_tables_metrics(
        tables_dir,
        _valid_metrics_summary(model_form="m48_other"),
        sidecar_name="m48_sep_wide",
    )
    assert rebrand_artifact.main(
        _golden_rebrand_argv(tmp_path, tables_dir)
    ) == 0
    new = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert new["metrics"] == existing
    assert contract.validate_artifact(new) is None


def test_rebrand_metrics_flag_replaces_only_metrics(tmp_path):
    # With --metrics the metrics block becomes the committed summary
    # while every other key is identical to a flag-less run.
    old = _v5_shaped_artifact()
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", old)
    assert rebrand_artifact.main(
        _golden_rebrand_argv(tmp_path, tmp_path / "none_tables")
    ) == 0
    baseline = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    _write_json(version_dir / "predictions.json", old)
    tables_dir = tmp_path / "tables"
    summary = _valid_metrics_summary(model_form="m48_sep_wide")
    _write_tables_metrics(
        tables_dir, summary, sidecar_name="m48_sep_wide"
    )
    assert rebrand_artifact.main(
        _golden_rebrand_argv(tmp_path, tables_dir, ["--metrics"])
    ) == 0
    new = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert new["metrics"] == summary
    assert contract.validate_artifact(new) is None
    baseline_rest = copy.deepcopy(baseline)
    new_rest = copy.deepcopy(new)
    baseline_rest.pop("metrics")
    new_rest.pop("metrics")
    assert new_rest == baseline_rest


def test_rebrand_metrics_flag_is_byte_identical_on_second_run(tmp_path):
    # A second --metrics run over its own output produces identical bytes.
    old = _v5_shaped_artifact()
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", old)
    tables_dir = tmp_path / "tables"
    summary = _valid_metrics_summary(model_form="m48_sep_wide")
    _write_tables_metrics(
        tables_dir, summary, sidecar_name="m48_sep_wide"
    )
    argv = _golden_rebrand_argv(tmp_path, tables_dir, ["--metrics"])
    assert rebrand_artifact.main(argv) == 0
    first = (version_dir / "predictions.json").read_bytes()
    assert rebrand_artifact.main(argv) == 0
    second = (version_dir / "predictions.json").read_bytes()
    assert second == first


def test_rebrand_metrics_flag_missing_summary_raises(tmp_path):
    # --metrics with no committed summary raises FileNotFoundError
    # naming the path and leaves predictions.json untouched.
    old = _v5_shaped_artifact()
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", old)
    before = (version_dir / "predictions.json").read_bytes()
    tables_dir = tmp_path / "tables"
    (tables_dir / "v1").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="metrics_summary.json"):
        rebrand_artifact.main(
            _golden_rebrand_argv(tmp_path, tables_dir, ["--metrics"])
        )
    assert (version_dir / "predictions.json").read_bytes() == before


def test_rebrand_metrics_flag_form_mismatch_raises(tmp_path):
    # --metrics with a summary whose map_model_form differs from the
    # live sidecar raises ValueError naming both.
    old = _v5_shaped_artifact()
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", old)
    tables_dir = tmp_path / "tables"
    _write_tables_metrics(
        tables_dir,
        _valid_metrics_summary(model_form="m48_other"),
        sidecar_name="m48_sep_wide",
    )
    with pytest.raises(ValueError, match="m48_other.*m48_sep_wide"):
        rebrand_artifact.main(
            _golden_rebrand_argv(tmp_path, tables_dir, ["--metrics"])
        )


def test_rebrand_pre_debut_artifact_changes_backing_counts(tmp_path):
    # A present pre_debut_identities.json under tables-dir/<version>
    # is loaded fail-soft and passed to make_team_history, so an
    # overridden page's data backing counts the matched identity's
    # history instead of reading zero.
    version_dir = tmp_path / "v1"
    artifact = _v6_shaped_artifact()
    for fixture in artifact["fixtures"]:
        fixture["team_a"]["id"] = "200"
        fixture["team_b"]["id"] = "999"
    _write_json(version_dir / "predictions.json", artifact)
    _branding_path, overrides, logo_root = _golden_identity_inputs(
        tmp_path
    )
    tables_dir = tmp_path / "tables"
    tables_version = tables_dir / "v1"
    tables_version.mkdir(parents=True)
    import pandas as pd

    pd.DataFrame(
        [
            {
                "match_id": "hist-0",
                "date": "2026-01-01",
                "status": "completed",
                "team1_id": "100",
                "team1_name": "History Team",
                "team2_id": "400",
                "team2_name": "Opponent",
            }
        ]
    ).to_parquet(tables_version / "matches.parquet", index=False)
    pd.DataFrame(
        [
            {
                "match_id": "hist-0",
                "map_index": 0,
                "map_name": "Ascent",
                "winner": "100",
                "team1_score": 13,
                "team2_score": 11,
            }
        ]
    ).to_parquet(tables_version / "maps.parquet", index=False)
    pd.DataFrame(
        [
            {"match_id": "hist-0", "side": 1, "team_id": "100",
             "team_name": "History Team",
             "team_identity_id": "ident100"},
            {"match_id": "hist-0", "side": 2, "team_id": "400",
             "team_name": "Opponent", "team_identity_id": "ident400"},
        ]
    ).to_parquet(tables_version / "team_identities.parquet", index=False)
    _write_json(
        tables_version / "pre_debut_identities.json",
        {
            "schema_version": 1,
            "entries": [
                {
                    "page_id": "200",
                    "decision": "continue",
                    "key": "100",
                    "page_last_side": None,
                    "retained": 3,
                }
            ],
        },
    )
    registry = _write_golden_registry(tmp_path)
    argv = [
        "--output-dir", str(tmp_path),
        "--site-version", "v1",
        "--tables-dir", str(tables_dir),
        "--branding-overrides", str(overrides),
        "--logo-root", str(logo_root),
        "--tracked-events", str(registry),
    ]
    assert rebrand_artifact.main(argv) == 0
    new = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(new) is None
    for fixture in new["fixtures"]:
        backing = fixture["data_backing"]
        assert backing["team_a"] == {
            "matches": 1, "maps": 1, "cold_start": False,
        }
