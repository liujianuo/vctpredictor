"""Tests for the P39b rebrand_artifact driver."""

import copy
import json
from pathlib import Path

import pytest

from drivers import rebrand_artifact
from presentation import branding, contract

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "export_golden_artifact.json"


def _v4_shaped_artifact():
    """Build a v4-shaped copy of the golden artifact (two-key teams).

    Args:
        Nothing.

    Returns:
        A deep-copied artifact dict with ``contract_version`` 4 and
        every ``team_a``/``team_b`` reduced to ``{"id", "name"}``.

    Raises:
        Nothing (the committed golden file is readable JSON).
    """
    artifact = json.loads(GOLDEN.read_text(encoding="utf-8"))
    artifact = copy.deepcopy(artifact)
    artifact["contract_version"] = 4
    for section in ("fixtures", "results"):
        for record in artifact[section]:
            for side in ("team_a", "team_b"):
                team = record[side]
                record[side] = {"id": team["id"], "name": team["name"]}
    return artifact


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


def _strip_v5_identity(artifact):
    """Strip v5 team identity and contract version from an artifact.

    Args:
        artifact: The v5 artifact dict to strip.

    Returns:
        A deep copy with every team reduced to ``{"id", "name"}`` and
        ``contract_version`` set to 4.

    Raises:
        Nothing.
    """
    stripped = copy.deepcopy(artifact)
    stripped["contract_version"] = 4
    for section in ("fixtures", "results"):
        for record in stripped[section]:
            for side in ("team_a", "team_b"):
                team = record[side]
                record[side] = {"id": team["id"], "name": team["name"]}
    return stripped


def test_rebrand_v4_artifact_only_changes_team_fields_and_version(
    tmp_path,
):
    # Rebranding a v4-shaped artifact yields a valid v5 artifact whose
    # only differences are team identity fields and contract_version.
    old = _v4_shaped_artifact()
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", old)
    overrides = tmp_path / "overrides.json"
    _write_json(
        overrides,
        {
            "schema_version": 1,
            "teams": {
                "A": {"reason": "test", "tag": "TA", "primary": "#ce0037"}
            },
        },
    )
    logo_root = tmp_path / "public"
    logo_root.mkdir()
    code = rebrand_artifact.main(
        [
            "--output-dir", str(tmp_path),
            "--site-version", "v1",
            "--branding-overrides", str(overrides),
            "--logo-root", str(logo_root),
        ]
    )
    assert code == 0
    new = json.loads(
        (version_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert contract.validate_artifact(new) is None
    assert new["contract_version"] == contract.CONTRACT_VERSION == 5
    assert _strip_v5_identity(new) == old
    for section in ("fixtures", "results"):
        for record in new[section]:
            for side in ("team_a", "team_b"):
                team = record[side]
                assert team["color"] is not None
                assert set(team) == {"id", "name", "tag", "logo", "color"}
    fixture_team_a = new["fixtures"][0]["team_a"]
    assert fixture_team_a["tag"] == "TA"
    assert fixture_team_a["color"]["light"] == (
        branding.theme_pair("#ce0037")[0]
    )


def test_rebrand_is_byte_identical_on_second_run(tmp_path):
    # A second rebrand run over its own output produces identical bytes.
    version_dir = tmp_path / "v1"
    _write_json(version_dir / "predictions.json", _v4_shaped_artifact())
    overrides = tmp_path / "missing_overrides.json"
    logo_root = tmp_path / "public"
    logo_root.mkdir()
    argv = [
        "--output-dir", str(tmp_path),
        "--site-version", "v1",
        "--branding-overrides", str(overrides),
        "--logo-root", str(logo_root),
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
            ]
        )


def test_rebrand_uses_tmp_logo_root_and_branding_file(tmp_path):
    # A digit-id team with a tmp branding entry and tmp logo file gets
    # the /logos/<id>.png path; without the file it stays null.
    artifact = _v4_shaped_artifact()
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
    # parse_args defaults: data, v1, repo overrides and web/public.
    args = rebrand_artifact.parse_args([])
    assert args.output_dir == "data"
    assert args.site_version == "v1"
    assert args.branding_overrides == str(
        REPO_ROOT / "team_branding_overrides.json"
    )
    assert args.logo_root == str(REPO_ROOT / "web" / "public")
