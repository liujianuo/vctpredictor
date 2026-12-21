"""Tests for ``drivers/check_artifact_noop.py`` (P42, task 131).

The driver is a pure decision gate over two parsed artifacts, so every
D8 rule is tested through ``decide`` (with hand-built dicts) and through
``main`` with temporary files and explicit argv. No test reads the wall
clock.
"""

import ast
import json
from pathlib import Path

import pytest

from drivers import check_artifact_noop as noop

REPO_ROOT = Path(__file__).resolve().parents[1]


def _artifact(generated_at="2027-01-11T03:00:00", **extra):
    """Build a minimal artifact dict for ``decide``.

    Args:
        generated_at: The top-level ``generated_at`` wire string.
        **extra: Additional top-level keys to merge into the dict.

    Returns:
        A dict with ``generated_at`` and any ``extra`` keys.

    Raises:
        Nothing.
    """
    data = {"generated_at": generated_at}
    data.update(extra)
    return data


def _write_json(tmp_path, payload, name):
    """Write a JSON payload (or raw text) to a temp file.

    Args:
        tmp_path: The pytest temporary directory.
        payload: A dict/list to serialize, or a raw string to write.
        name: The filename under ``tmp_path``.

    Returns:
        The written :class:`pathlib.Path`.

    Raises:
        OSError: If the file cannot be written.
    """
    path = tmp_path / name
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return path


def _run_main(capsys, argv):
    """Run ``check_artifact_noop.main(argv)`` and capture output.

    Args:
        capsys: The pytest capture fixture.
        argv: The full argv list.

    Returns:
        A ``(return_code, stdout, stderr)`` tuple.
    """
    code = noop.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --- D8 rules -----------------------------------------------------------


def test_current_unreadable_commits():
    # Rule 1: a missing/unreadable/invalid/non-object current commits.
    commit, reason = noop.decide(_artifact(), None)
    assert commit is True
    assert reason == "current artifact unreadable"


def test_current_non_object_is_unreadable_via_loader(tmp_path):
    # Rule 1 through the file loader: a JSON list root is unreadable.
    current = _write_json(tmp_path, ["not", "object"], "current.json")
    previous = _write_json(tmp_path, _artifact(), "previous.json")
    assert noop._load_object(str(current)) is None
    assert noop._load_object(str(previous)) is not None


def test_previous_missing_commits():
    # Rule 2: a missing/unreadable previous artifact commits.
    commit, reason = noop.decide(None, _artifact())
    assert commit is True
    assert reason == "no previous artifact"


def test_content_changed_commits():
    # Rule 3: any non-volatile difference commits.
    previous = _artifact(
        fixtures=[{"match_id": "1", "scheduled_at": "2027-01-11T05:00:00"}]
    )
    current = _artifact(
        generated_at="2027-01-11T03:10:00",
        fixtures=[{"match_id": "1", "scheduled_at": "2027-01-11T06:00:00"}],
    )
    commit, reason = noop.decide(previous, current)
    assert commit is True
    assert reason == "content changed"


def test_volatile_only_change_skips():
    # Rule 5: only generated_at and the home window moved -> skip.
    previous = _artifact(
        generated_at="2027-01-11T03:00:00",
        home={
            "window_start": "2027-01-11T03:00:00",
            "window_end": "2027-01-11T09:00:00",
            "count": 2,
        },
    )
    current = _artifact(
        generated_at="2027-01-11T03:20:00",
        home={
            "window_start": "2027-01-11T03:20:00",
            "window_end": "2027-01-11T09:20:00",
            "count": 2,
        },
    )
    commit, reason = noop.decide(previous, current)
    assert commit is False
    assert reason == "only generated_at/home window moved"


def test_decide_does_not_mutate_inputs():
    # The volatile-field stripping works on deep copies.
    previous = _artifact(home={"window_start": "a", "window_end": "b"})
    current = _artifact(
        generated_at="2027-01-11T03:01:00",
        home={"window_start": "c", "window_end": "d"},
    )
    noop.decide(previous, current)
    assert previous["home"] == {"window_start": "a", "window_end": "b"}
    assert "generated_at" in previous
    assert "generated_at" in current


def test_home_absent_on_both_sides_skips():
    # Both artifacts lacking home still compare equal after stripping.
    previous = _artifact(generated_at="2027-01-11T03:00:00")
    current = _artifact(generated_at="2027-01-11T03:05:00")
    commit, _ = noop.decide(previous, current)
    assert commit is False


def test_home_absent_one_side_is_content_changed():
    # home present on one side only is a real content difference.
    previous = _artifact(home={"window_start": "a", "window_end": "b"})
    current = _artifact(generated_at="2027-01-11T03:05:00")
    commit, reason = noop.decide(previous, current)
    assert commit is True
    assert reason == "content changed"


def test_home_non_object_is_not_stripped():
    # A non-object home is compared verbatim.
    previous = _artifact(home="weird")
    current = _artifact(
        generated_at="2027-01-11T03:05:00", home="different"
    )
    commit, reason = noop.decide(previous, current)
    assert commit is True
    assert reason == "content changed"


def test_heartbeat_boundaries():
    # 23h59m since the committed artifact skips; 24h commits.
    previous = _artifact(generated_at="2027-01-11T00:00:00")
    current = _artifact(generated_at="2027-01-11T23:59:00")
    commit, reason = noop.decide(previous, current)
    assert commit is False
    assert reason == "only generated_at/home window moved"
    current = _artifact(generated_at="2027-01-12T00:00:00")
    commit, reason = noop.decide(previous, current)
    assert commit is True
    assert reason == "heartbeat: 24h since the committed artifact"


def test_heartbeat_custom_hours_and_fraction():
    # A custom heartbeat and a fractional elapsed time format compactly.
    previous = _artifact(generated_at="2027-01-11T00:00:00")
    current = _artifact(generated_at="2027-01-11T03:30:00")
    commit, reason = noop.decide(
        previous, current, heartbeat_hours=3
    )
    assert commit is True
    assert reason == "heartbeat: 3.5h since the committed artifact"


def test_unparseable_generated_at_commits():
    # Rule 4: either generated_at unparseable forces a commit.
    previous = _artifact(generated_at="bad")
    current = _artifact(generated_at="2027-01-11T03:00:00")
    commit, reason = noop.decide(previous, current)
    assert commit is True
    assert "heartbeat" in reason
    commit, reason = noop.decide(_artifact(), _artifact("bad"))
    assert commit is True
    assert "heartbeat" in reason


# --- main: output, summary, exit codes ---------------------------------


def test_main_skip_writes_output_and_summary(tmp_path, capsys):
    # A skip prints one line, appends it to summary and writes commit=false
    # plus reason= to GitHub output.
    previous = _write_json(
        tmp_path,
        _artifact(generated_at="2027-01-11T03:00:00"),
        "previous.json",
    )
    current = _write_json(
        tmp_path,
        _artifact(generated_at="2027-01-11T03:10:00"),
        "current.json",
    )
    summary = tmp_path / "summary.txt"
    out_path = tmp_path / "ghout.txt"
    code, out, err = _run_main(
        capsys,
        [
            "--previous",
            str(previous),
            "--current",
            str(current),
            "--summary",
            str(summary),
            "--github-output",
            str(out_path),
        ],
    )
    assert code == 0
    assert err == ""
    assert "artifact-noop: skip — only generated_at/home window moved" in out
    assert "artifact-noop: skip" in summary.read_text(encoding="utf-8")
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "commit=false"
    assert lines[1] == "reason=only generated_at/home window moved"


def test_main_commit_writes_output(tmp_path, capsys):
    # A commit writes commit=true and the matching reason.
    previous = _write_json(tmp_path, _artifact(), "previous.json")
    current = _write_json(
        tmp_path,
        _artifact(fixtures=[{"match_id": "9"}]),
        "current.json",
    )
    out_path = tmp_path / "ghout.txt"
    code, out, _ = _run_main(
        capsys,
        [
            "--previous",
            str(previous),
            "--current",
            str(current),
            "--github-output",
            str(out_path),
        ],
    )
    assert code == 0
    assert "artifact-noop: commit — content changed" in out
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert lines == ["commit=true", "reason=content changed"]


def test_main_missing_current_commits(tmp_path, capsys):
    # A missing current artifact commits with the rule-1 reason.
    previous = _write_json(tmp_path, _artifact(), "previous.json")
    out_path = tmp_path / "ghout.txt"
    code, out, _ = _run_main(
        capsys,
        [
            "--previous",
            str(previous),
            "--current",
            str(tmp_path / "missing.json"),
            "--github-output",
            str(out_path),
        ],
    )
    assert code == 0
    assert "current artifact unreadable" in out
    assert "commit=true" in out_path.read_text(encoding="utf-8")


def test_main_custom_heartbeat_and_invalid_usage(tmp_path, capsys):
    # --heartbeat-hours reaches decide; invalid values are usage errors
    # exiting 2.
    previous = _write_json(
        tmp_path,
        _artifact(generated_at="2027-01-11T00:00:00"),
        "previous.json",
    )
    current = _write_json(
        tmp_path,
        _artifact(generated_at="2027-01-11T02:00:00"),
        "current.json",
    )
    code, out, _ = _run_main(
        capsys,
        [
            "--previous",
            str(previous),
            "--current",
            str(current),
            "--heartbeat-hours",
            "1",
        ],
    )
    assert code == 0
    assert "heartbeat: 2h" in out
    with pytest.raises(SystemExit) as excinfo:
        noop.main(
            [
                "--previous",
                str(previous),
                "--current",
                str(current),
                "--heartbeat-hours",
                "-1",
            ]
        )
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        noop.main(["--previous", str(previous)])
    assert excinfo.value.code == 2


# --- AST stdlib-only guard ---------------------------------------------


def test_module_imports_only_stdlib():
    # The refresh job's no-op step must stay stdlib-only.
    allowed = {
        "argparse",
        "copy",
        "datetime",
        "json",
        "math",
        "pathlib",
        "sys",
        "typing",
        "__future__",
    }
    source = Path(noop.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in allowed:
                    offenders.append(top)
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top not in allowed:
                offenders.append(top)
    assert offenders == []
