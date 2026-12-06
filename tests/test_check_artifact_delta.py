"""Tests for ``drivers/check_artifact_delta.py`` (P23, task 081).

The driver is a pure decision gate over JSON files, so every rule is
exercised by calling :func:`drivers.check_artifact_delta.main` directly
with explicit argv, writing artifacts/configs/provenance into
``tmp_path``. No network, no ``slow`` marker, and no real driver runs.
"""

import copy
import json
import re
from pathlib import Path

import pytest

from drivers import check_artifact_delta

DEV_ARTIFACT = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "presentation"
    / "dev_artifact.json"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = REPO_ROOT / "automation.json"


def _load_dev_artifact() -> dict:
    """Load the P1 development artifact fixture as a fresh deep copy.

    Returns:
        A deep copy of the checked-in ``dev_artifact.json``, so callers
        may mutate it freely without corrupting the shared fixture.

    Raises:
        FileNotFoundError: If the fixture is missing.
        json.JSONDecodeError: If the fixture is not valid JSON.
    """
    return copy.deepcopy(json.loads(DEV_ARTIFACT.read_text(encoding="utf-8")))


def _make_artifact(team_pairs):
    """Build a schema-valid artifact with one fixture per team pair.

    Clones the first ``dev_artifact.json`` fixture as a template (so the
    outcome/scoreline/veto/leverage fields stay schema-consistent) and
    swaps only ``match_id`` and the two team records. Team ids become
    the only thing the delta gate's team-set rule cares about, so the
    helper gives full control over fixture count and team overlap.

    Args:
        team_pairs: An iterable of ``(team_a_id, team_b_id)`` strings.

    Returns:
        An artifact dict whose ``fixtures`` list has one entry per pair,
        with unique synthetic match ids and team records built from the
        pair's ids.
    """
    base = _load_dev_artifact()
    template = base["fixtures"][0]
    fixtures = []
    for i, (a_id, b_id) in enumerate(team_pairs):
        fixture = copy.deepcopy(template)
        fixture["match_id"] = f"t{i:03d}"
        fixture["team_a"] = {"id": a_id, "name": f"Team {a_id}"}
        fixture["team_b"] = {"id": b_id, "name": f"Team {b_id}"}
        fixtures.append(fixture)
    base["fixtures"] = fixtures
    return base


def _write_new(tmp_path, artifact, version="v1"):
    """Write ``artifact`` to ``<tmp_path>/<version>/predictions.json``.

    Args:
        tmp_path: The pytest temporary directory.
        artifact: The artifact dict to serialize.
        version: The version subdirectory name (default ``"v1"``).

    Returns:
        The path written, as a :class:`pathlib.Path`.

    Raises:
        OSError: If the directory or file cannot be created/written.
    """
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    path = version_dir / "predictions.json"
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return path


def _write_provenance(tmp_path, data, version="v1"):
    """Write ``data`` to ``<tmp_path>/<version>/model_provenance.json``.

    Args:
        tmp_path: The pytest temporary directory.
        data: The provenance dict to serialize.
        version: The version subdirectory name (default ``"v1"``).

    Returns:
        The path written, as a :class:`pathlib.Path`.

    Raises:
        OSError: If the directory or file cannot be created/written.
    """
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    path = version_dir / "model_provenance.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _write_config(tmp_path, config, name="automation.json"):
    """Write an automation config dict to ``tmp_path``.

    Args:
        tmp_path: The pytest temporary directory.
        config: The config dict to serialize.
        name: The config filename (default ``"automation.json"``).

    Returns:
        The path written, as a :class:`pathlib.Path`.

    Raises:
        OSError: If the file cannot be created/written.
    """
    path = tmp_path / name
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


def _base_args(tmp_path, version="v1"):
    """Return the common ``--output-dir/--version/--config`` argv tail.

    Uses the checked-in ``automation.json`` (which carries the D6
    defaults) so the helper never writes a file and so a test's own
    ``--config <path>`` appended after this tail wins via argparse's
    last-flag-wins behaviour.

    Args:
        tmp_path: The pytest temporary directory.
        version: The version subdirectory name (default ``"v1"``).

    Returns:
        A list of argv strings pointing at ``tmp_path`` and the shipped
        config.
    """
    return [
        "--output-dir",
        str(tmp_path),
        "--version",
        version,
        "--config",
        str(SHIPPED_CONFIG),
    ]


def _run_main(capsys, argv):
    """Run ``check_artifact_delta.main(argv)`` and capture stdout.

    Args:
        capsys: The pytest stdout/stderr capture fixture.
        argv: The full argv list to pass to ``main``.

    Returns:
        A ``(return_code, stdout, stderr)`` tuple.
    """
    code = check_artifact_delta.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_no_previous_is_skip(tmp_path, capsys):
    # Rule 2: no previous artifact establishes a baseline (exit 0).
    _write_new(tmp_path, _make_artifact([("a", "b"), ("c", "d")]))
    code, out, _ = _run_main(capsys, _base_args(tmp_path))
    assert code == 0
    assert "artifact-delta: SKIP" in out
    assert "baseline established" in out


def test_unparseable_previous_is_skip_with_warning(tmp_path, capsys, caplog):
    # Rule 2: a present-but-unparseable previous is SKIP, not FAIL, and
    # must log a loud warning so the wedge is visible.
    _write_new(tmp_path, _make_artifact([("a", "b")]))
    prev = tmp_path / "previous.json"
    prev.write_text("not json\n", encoding="utf-8")
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(prev)]
    )
    assert code == 0
    assert "artifact-delta: SKIP" in out
    assert "not valid JSON" in caplog.text


def test_within_margins_is_pass(tmp_path, capsys):
    # Rule 9: same counts and same team set pass.
    artifact = _make_artifact([("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")])
    new_path = _write_new(tmp_path, artifact)
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(new_path)]
    )
    assert code == 0
    assert "artifact-delta: PASS" in out


def test_count_jump_beyond_margin_fails(tmp_path, capsys):
    # Rule 7: a 4 → 9 jump (delta 5) exceeds max(4, 0.6*4) = 4.
    old = _make_artifact([("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")])
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    new = _make_artifact(
        [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h"), ("i", "j"),
         ("k", "l"), ("m", "n"), ("o", "p"), ("q", "r")]
    )
    _write_new(tmp_path, new)
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(prev_path)]
    )
    assert code == 1
    assert "artifact-delta: FAIL" in out
    assert "beyond margin" in out


def test_count_drop_beyond_margin_fails(tmp_path, capsys):
    # Rule 7: a 10 → 3 drop (delta 7) exceeds max(4, 0.6*10) = 6.
    pairs = [(f"t{i}a", f"t{i}b") for i in range(10)]
    old = _make_artifact(pairs)
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    _write_new(tmp_path, _make_artifact(pairs[:3]))
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(prev_path)]
    )
    assert code == 1
    assert "artifact-delta: FAIL" in out


def test_count_margin_boundary(tmp_path, capsys):
    # Rule 7 boundary: delta == threshold passes, threshold + 1 fails.
    old = _make_artifact([("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")])
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    # 4 → 8 is delta 4 == threshold → PASS.
    _write_new(
        tmp_path,
        _make_artifact(
            [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h"),
             ("i", "j"), ("k", "l"), ("m", "n"), ("o", "p")]
        ),
    )
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(prev_path)]
    )
    assert code == 0
    assert "artifact-delta: PASS" in out
    # 4 → 9 is delta 5 == threshold + 1 → FAIL.
    _write_new(
        tmp_path,
        _make_artifact(
            [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h"),
             ("i", "j"), ("k", "l"), ("m", "n"), ("o", "p"), ("q", "r")]
        ),
    )
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(prev_path)]
    )
    assert code == 1
    assert "artifact-delta: FAIL" in out


def test_jaccard_below_minimum_fails(tmp_path, capsys):
    # Rule 8: same count but a disjoint team set → FAIL on Jaccard.
    old = _make_artifact([("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")])
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    _write_new(
        tmp_path,
        _make_artifact([("w", "x"), ("y", "z"), ("s", "t"), ("u", "v")]),
    )
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(prev_path)]
    )
    assert code == 1
    assert "artifact-delta: FAIL" in out
    assert "Jaccard" in out


def test_drop_to_zero_outside_window_alerts(tmp_path, capsys):
    # Rule 4 (outside): a drop to zero with no off-season window → ALERT.
    old = _make_artifact([("a", "b"), ("c", "d")])
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    _write_new(tmp_path, _make_artifact([]))
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(prev_path)]
    )
    assert code == 0
    assert "artifact-delta: ALERT" in out


def test_drop_to_zero_inside_window_quiet(tmp_path, capsys):
    # Rule 4 (inside): a drop to zero inside a window is QUIET, with both
    # inclusive edges counting as inside.
    old = _make_artifact([("a", "b"), ("c", "d")])
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    config = _write_config(
        tmp_path,
        {
            "artifact_delta": {
                "max_count_change_fraction": 0.6,
                "min_count_change_abs": 4,
                "min_team_jaccard": 0.2,
                "off_season_windows": [
                    {"start": "2026-09-10", "end": "2026-09-20"}
                ],
            }
        },
    )
    _write_new(tmp_path, _make_artifact([]))
    for today in ("2026-09-10", "2026-09-20"):
        code, out, _ = _run_main(
            capsys,
            _base_args(tmp_path)
            + ["--previous", str(prev_path), "--config", str(config),
               "--today", today],
        )
        assert code == 0
        assert "artifact-delta: QUIET" in out
    # Just outside the window on either side → ALERT.
    for today in ("2026-09-09", "2026-09-21"):
        code, out, _ = _run_main(
            capsys,
            _base_args(tmp_path)
            + ["--previous", str(prev_path), "--config", str(config),
               "--today", today],
        )
        assert code == 0
        assert "artifact-delta: ALERT" in out


def test_zero_to_zero_and_zero_to_n_pass(tmp_path, capsys):
    # Rules 5 and 6: no basis for a ratio, so both are PASS.
    empty = _make_artifact([])
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(empty) + "\n", encoding="utf-8")
    _write_new(tmp_path, _make_artifact([]))
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(prev_path)]
    )
    assert code == 0
    assert "artifact-delta: PASS" in out
    assert "no fixtures before or after" in out
    _write_new(tmp_path, _make_artifact([("a", "b")]))
    code, out, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--previous", str(prev_path)]
    )
    assert code == 0
    assert "artifact-delta: PASS" in out
    assert "season resumed" in out


def test_baseline_reset_overrides_failures(tmp_path, capsys):
    # Rule 3: --baseline-reset accepts a count jump and a team swap.
    old = _make_artifact([("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")])
    prev_path = tmp_path / "prev.json"
    prev_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    _write_new(
        tmp_path,
        _make_artifact(
            [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h"),
             ("i", "j"), ("k", "l"), ("m", "n"), ("o", "p"), ("q", "r")]
        ),
    )
    code, out, _ = _run_main(
        capsys,
        _base_args(tmp_path)
        + ["--previous", str(prev_path), "--baseline-reset"],
    )
    assert code == 0
    assert "artifact-delta: RESET" in out
    # A disjoint team set is also accepted under reset.
    _write_new(
        tmp_path,
        _make_artifact([("w", "x"), ("y", "z"), ("s", "t"), ("u", "v")]),
    )
    code, out, _ = _run_main(
        capsys,
        _base_args(tmp_path)
        + ["--previous", str(prev_path), "--baseline-reset"],
    )
    assert code == 0
    assert "artifact-delta: RESET" in out


def test_empty_team_id_fails_even_without_previous(tmp_path, capsys):
    # Rule 1 precedes rule 2: an empty team id fails even with no previous.
    artifact = _make_artifact([("a", "b")])
    artifact["fixtures"][0]["team_a"]["id"] = ""
    _write_new(tmp_path, artifact)
    code, out, _ = _run_main(capsys, _base_args(tmp_path))
    assert code == 1
    assert "artifact-delta: FAIL" in out
    assert "empty team_a.id" in out


def test_schema_invalid_new_fails(tmp_path, capsys):
    # Rule 1: a fixture missing team_a fails schema validation → FAIL.
    artifact = _make_artifact([("a", "b")])
    del artifact["fixtures"][0]["team_a"]
    _write_new(tmp_path, artifact)
    code, out, _ = _run_main(capsys, _base_args(tmp_path))
    assert code == 1
    assert "artifact-delta: FAIL" in out
    assert "schema validation failed" in out


def test_schema_invalid_github_output_is_two_single_line_entries(
    tmp_path, capsys
):
    # Finding 2: a schema-invalid artifact's reason must collapse to one
    # line (and stay a legal `key=value` value), so $GITHUB_OUTPUT is a
    # two-line file instead of a hundreds-of-lines sub-schema dump.
    artifact = _make_artifact([("a", "b")])
    del artifact["fixtures"][0]["team_a"]
    _write_new(tmp_path, artifact)
    out_path = tmp_path / "ghout.txt"
    code, _, _ = _run_main(
        capsys, _base_args(tmp_path) + ["--github-output", str(out_path)]
    )
    assert code == 1
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        assert re.match(r"^\w+=", line)


def test_missing_new_artifact_exits_2(tmp_path, capsys):
    # Exit 2 for a missing new file (no predictions.json written).
    code, out, err = _run_main(capsys, _base_args(tmp_path))
    assert code == 2
    assert out == ""
    assert "cannot read new artifact" in err


def test_invalid_today_is_usage_error(tmp_path, capsys):
    # Finding 6: a malformed --today must be a usage error (SystemExit 2
    # with a stderr message), not a traceback carrying the FAIL code 1.
    _write_new(tmp_path, _make_artifact([("a", "b")]))
    with pytest.raises(SystemExit) as excinfo:
        check_artifact_delta.main(
            _base_args(tmp_path) + ["--today", "2026-13-01"]
        )
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "invalid --today" in captured.err


def test_unparseable_new_artifact_exits_2(tmp_path, capsys):
    # Exit 2 for an unparseable new file.
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True)
    (version_dir / "predictions.json").write_text(
        "not json\n", encoding="utf-8"
    )
    code, _out, err = _run_main(capsys, _base_args(tmp_path))
    assert code == 2
    assert "cannot read new artifact" in err


@pytest.mark.parametrize(
    "config",
    [
        # Unknown top-level key.
        {"artifact_delta": {}, "bogus": 1},
        # start after end.
        {
            "artifact_delta": {
                "off_season_windows": [
                    {"start": "2026-12-31", "end": "2026-01-01"}
                ]
            }
        },
        # Bad date.
        {
            "artifact_delta": {
                "off_season_windows": [
                    {"start": "not-a-date", "end": "2026-01-01"}
                ]
            }
        },
        # Fraction above 1.
        {"artifact_delta": {"max_count_change_fraction": 1.5}},
        # Negative absolute count.
        {"artifact_delta": {"min_count_change_abs": -1}},
    ],
)
def test_config_errors_exit_2(tmp_path, capsys, config):
    # D5 strict validation: every malformed config exits 2, no driver run.
    _write_new(tmp_path, _make_artifact([("a", "b")]))
    config_path = _write_config(tmp_path, config)
    code, out, err = _run_main(
        capsys,
        _base_args(tmp_path) + ["--config", str(config_path)],
    )
    assert code == 2
    assert out == ""
    assert "invalid config" in err


def test_summary_appends_with_age_line(tmp_path, capsys):
    # The summary is appended (pre-existing content kept) and holds the
    # status, both counts and the fitted-artifact age from --today.
    _write_new(tmp_path, _make_artifact([("a", "b")]))
    _write_provenance(
        tmp_path,
        {
            "git_sha": "abcdef1234567890",
            "trained_at": "2026-09-05T18:24:00",
            "drivers": [],
        },
    )
    summary = tmp_path / "summary.md"
    summary.write_text("PRE-EXISTING\n", encoding="utf-8")
    code, _, _ = _run_main(
        capsys,
        _base_args(tmp_path)
        + ["--summary", str(summary), "--today", "2026-09-15"],
    )
    assert code == 0
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("PRE-EXISTING\n")
    assert "## Artifact delta" in text
    assert "**Status:** SKIP" in text
    assert "**Fixtures:** 0 → 1" in text
    assert "age 10 days" in text


def test_missing_provenance_unstamped(tmp_path, capsys):
    # The age line degrades to UNSTAMPED when provenance is missing.
    _write_new(tmp_path, _make_artifact([("a", "b")]))
    summary = tmp_path / "summary.md"
    code, _, _ = _run_main(
        capsys,
        _base_args(tmp_path) + ["--summary", str(summary)],
    )
    assert code == 0
    assert "UNSTAMPED" in summary.read_text(encoding="utf-8")


def test_github_output_lines(tmp_path, capsys):
    # The GITHUB_OUTPUT contract gets status= and reason= lines.
    _write_new(tmp_path, _make_artifact([("a", "b")]))
    out_path = tmp_path / "ghout.txt"
    code, _, _ = _run_main(
        capsys,
        _base_args(tmp_path) + ["--github-output", str(out_path)],
    )
    assert code == 0
    text = out_path.read_text(encoding="utf-8")
    assert "status=skip\n" in text
    assert (
        "reason=no previous committed artifact; baseline established\n"
        in text
    )


def test_shipped_automation_config_loads():
    # The checked-in automation.json must satisfy the driver's own strict
    # loader, or the scheduled workflow would fail on its default config.
    config = check_artifact_delta.load_config(str(SHIPPED_CONFIG))
    assert config["max_count_change_fraction"] == 0.6
    assert config["min_count_change_abs"] == 4
    assert config["min_team_jaccard"] == 0.2
    assert config["off_season_windows"] == []
