"""Tests for the P39b/P41a rebrand_artifact driver (contract v6)."""

import copy
import json
from pathlib import Path

import pytest

from drivers import rebrand_artifact
from presentation import contract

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


def _strip_v6_display(artifact, version=5):
    """Strip the v6 display-only event/home fields from an artifact.

    Args:
        artifact: The artifact dict to strip.
        version: The ``contract_version`` to set on the result (5 for a
            v5-shaped input).

    Returns:
        A deep copy with ``events``/``home`` removed, each record's
        ``event_id``/``event_key`` (and fixture ``in_home_window``)
        removed, and ``contract_version`` set to ``version``.

    Raises:
        Nothing.
    """
    stripped = copy.deepcopy(artifact)
    stripped.pop("events", None)
    stripped.pop("home", None)
    stripped["contract_version"] = version
    for record in stripped["fixtures"]:
        for key in ("event_id", "event_key", "in_home_window"):
            record.pop(key, None)
    for record in stripped["results"]:
        for key in ("event_id", "event_key"):
            record.pop(key, None)
    return stripped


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
    logo_root.mkdir()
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
    assert new["contract_version"] == contract.CONTRACT_VERSION == 6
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
    assert args.branding_overrides == str(
        REPO_ROOT / "team_branding_overrides.json"
    )
    assert args.logo_root == str(REPO_ROOT / "web" / "public")
    assert args.tracked_events == str(REPO_ROOT / "tracked_events.json")
