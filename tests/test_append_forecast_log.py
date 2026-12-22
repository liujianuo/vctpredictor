"""Driver tests for ``drivers/append_forecast_log.py`` (P30).

Uses ``tmp_path`` scratch ``--output-dir`` trees and the checked-in
golden presentation artifacts under ``tests/fixtures/``, so no test
depends on in-season ``data/`` content and none performs network or real
driver work.
"""

import json
import logging
import math
import os
from pathlib import Path

import pytest

from drivers.append_forecast_log import main
from presentation import events
from presentation.contract import ValidationError, validate_artifact
from presentation.forecast_log import (
    build_entry,
    build_retrospective_entry,
    read_log,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _golden(name):
    """Load a checked-in golden presentation artifact from tests/fixtures/.

    Args:
        name: The artifact filename relative to ``tests/fixtures/``
            (e.g. ``"export_golden_artifact.json"`` or
            ``"presentation/dev_artifact.json"``).

    Returns:
        The parsed artifact dict.

    Raises:
        FileNotFoundError: If the golden file does not exist.
        json.JSONDecodeError: If the golden file is not valid JSON.
    """
    return json.loads(
        (REPO_ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8")
    )


def _reindex_artifact(artifact):
    """Re-derive the v6 event index and home window on an artifact.

    Args:
        artifact: The artifact dict to reindex (mutated in place).

    Returns:
        The same artifact dict with ``fixtures``/``results`` annotated
        and ``events``/``home`` recomputed against ``generated_at``.

    Raises:
        ValueError: If ``generated_at`` is unparseable.
    """
    fixtures, results, event_list, home, _stats = (
        events.apply_event_index(
            artifact["fixtures"],
            artifact["results"],
            generated_at=artifact["generated_at"],
        )
    )
    artifact["fixtures"] = fixtures
    artifact["results"] = results
    artifact["events"] = event_list
    artifact["home"] = home
    return artifact


def _write_predictions(tmp_path, artifact, version="v1"):
    """Write an artifact dict to ``tmp_path/<version>/predictions.json``.

    Creates the version directory and writes the repo's standard
    ``json.dumps(..., indent=2, sort_keys=True) + "\\n"`` serialization,
    matching what the export driver produces.

    Args:
        tmp_path: The pytest temporary directory.
        artifact: The artifact dict to write.
        version: The dataset version subdirectory name.

    Returns:
        None.

    Raises:
        OSError: If the directory/file cannot be written.
    """
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / "predictions.json").write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_missing_predictions_returns_2(tmp_path):
    # No predictions.json for the version -> exit 2 (the missing-input
    # convention), and no forecast log is created.
    assert main(["--version", "v1", "--output-dir", str(tmp_path)]) == 2
    assert not (tmp_path / "v1" / "forecast_log.jsonl").exists()


def test_off_season_creates_no_log(tmp_path):
    # An off-season artifact (0 fixtures) with no existing log exits 0 and
    # creates no file.
    _write_predictions(tmp_path, _golden("presentation/edge_off_season.json"))
    assert main(["--version", "v1", "--output-dir", str(tmp_path)]) == 0
    assert not (tmp_path / "v1" / "forecast_log.jsonl").exists()


def test_first_run_creates_file_with_parseable_lines(tmp_path):
    # First run appends one line per upcoming fixture; each line is a
    # JSON object with log_schema 1.
    _write_predictions(tmp_path, _golden("export_golden_artifact.json"))
    assert main(["--version", "v1", "--output-dir", str(tmp_path)]) == 0
    log_path = tmp_path / "v1" / "forecast_log.jsonl"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        entry = json.loads(line)
        assert entry["log_schema"] == 1
        assert "content_hash" in entry
        assert "fixture" in entry


def test_rerun_is_noop_with_unchanged_bytes_and_mtime(tmp_path):
    # A rerun with the same artifact leaves the file's bytes and mtime
    # untouched (no rewrite).
    artifact = _golden("export_golden_artifact.json")
    _write_predictions(tmp_path, artifact)
    argv = ["--version", "v1", "--output-dir", str(tmp_path)]
    assert main(argv) == 0
    log_path = tmp_path / "v1" / "forecast_log.jsonl"
    before = log_path.read_bytes()
    before_mtime = os.stat(log_path).st_mtime_ns

    assert main(argv) == 0
    assert log_path.read_bytes() == before
    assert os.stat(log_path).st_mtime_ns == before_mtime


def test_changed_artifact_appends_prefix(tmp_path):
    # A changed forecast appends; the earlier bytes remain an exact prefix
    # (append-only).
    artifact = _golden("export_golden_artifact.json")
    _write_predictions(tmp_path, artifact)
    argv = ["--version", "v1", "--output-dir", str(tmp_path)]
    assert main(argv) == 0
    log_path = tmp_path / "v1" / "forecast_log.jsonl"
    before = log_path.read_bytes()

    old = artifact["fixtures"][0]["overall"]["p_a_wins_series"]
    artifact["fixtures"][0]["overall"]["p_a_wins_series"] = (
        0.1 if old > 0.5 else 0.9
    )
    validate_artifact(artifact)
    _write_predictions(tmp_path, artifact)
    assert main(argv) == 0
    after = log_path.read_bytes()
    assert len(after) > len(before)
    assert after[: len(before)] == before


def _perturb_floats(value):
    """Return a deep copy with every float moved one ulp toward zero.

    Walks dicts and lists recursively; booleans and non-float scalars
    are returned unchanged. Used to simulate floating-point export noise
    between machines (M54).

    Args:
        value: Any JSON-like value (dict, list, float, int, bool, str,
            None).

    Returns:
        A structurally identical copy where every float ``x`` is
        ``math.nextafter(x, 0.0)``.

    Raises:
        Nothing.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return math.nextafter(value, 0.0)
    if isinstance(value, list):
        return [_perturb_floats(item) for item in value]
    if isinstance(value, dict):
        return {key: _perturb_floats(item) for key, item in value.items()}
    return value


def test_float_noise_rerun_is_noop_and_real_change_appends(tmp_path, caplog):
    # M54 7: perturbing every float by one ulp toward 0 is noise-only,
    # so the rerun leaves the log's bytes and mtime untouched and the
    # INFO summary reports appended 0; a 1e-6 probability change then
    # appends exactly one line. Every perturbed value still passes
    # contract validation, so the whole artifact is perturbed.
    caplog.set_level(logging.INFO, logger="drivers.append_forecast_log")
    artifact = _golden("export_golden_artifact.json")
    _write_predictions(tmp_path, artifact)
    argv = ["--version", "v1", "--output-dir", str(tmp_path)]
    assert main(argv) == 0
    log_path = tmp_path / "v1" / "forecast_log.jsonl"
    before = log_path.read_bytes()
    before_mtime = os.stat(log_path).st_mtime_ns

    noisy = _perturb_floats(artifact)
    validate_artifact(noisy)
    _write_predictions(tmp_path, noisy)
    caplog.clear()
    assert main(argv) == 0
    assert log_path.read_bytes() == before
    assert os.stat(log_path).st_mtime_ns == before_mtime
    assert "appended 0" in caplog.text

    changed = _perturb_floats(artifact)
    changed["fixtures"][0]["overall"]["p_a_wins_series"] += 1e-6
    validate_artifact(changed)
    _write_predictions(tmp_path, changed)
    assert main(argv) == 0
    after = log_path.read_bytes()
    assert after.startswith(before)
    new_lines = after[len(before):].decode("utf-8").splitlines()
    assert len(new_lines) == 1


def test_corrupt_existing_log_raises_and_file_unchanged(tmp_path):
    # A malformed existing log raises ValueError and is never repaired.
    _write_predictions(tmp_path, _golden("export_golden_artifact.json"))
    log_path = tmp_path / "v1" / "forecast_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("{not json\n", encoding="utf-8")
    before = log_path.read_bytes()

    with pytest.raises(ValueError, match="line 1"):
        main(["--version", "v1", "--output-dir", str(tmp_path)])
    assert log_path.read_bytes() == before


def test_invalid_artifact_raises(tmp_path):
    # An artifact that fails contract validation raises (not a soft miss).
    artifact = _golden("export_golden_artifact.json")
    del artifact["fixtures"]
    _write_predictions(tmp_path, artifact)
    with pytest.raises(ValidationError):
        main(["--version", "v1", "--output-dir", str(tmp_path)])
    assert not (tmp_path / "v1" / "forecast_log.jsonl").exists()


def test_log_with_unicode_line_separators_round_trips(tmp_path):
    # review#1: entries are written with ensure_ascii=False, so a string
    # value may carry raw U+2028/U+0085; read_log must split on "\n" only
    # and never splitlines(), otherwise the log becomes unreadable.
    artifact = _golden("export_golden_artifact.json")
    artifact["fixtures"] = [artifact["fixtures"][0]]
    artifact["fixtures"][0]["event"] = "A\u2028B\u0085C"
    _reindex_artifact(artifact)
    validate_artifact(artifact)
    _write_predictions(tmp_path, artifact)
    argv = ["--version", "v1", "--output-dir", str(tmp_path)]
    assert main(argv) == 0

    log_path = tmp_path / "v1" / "forecast_log.jsonl"
    text = log_path.read_text(encoding="utf-8")
    assert text.count("\n") == 1
    assert "\u2028" in text
    assert "\u0085" in text
    entries = read_log(log_path)
    assert len(entries) == 1
    assert entries[0]["fixture"]["event"] == "A\u2028B\u0085C"

    # A rerun still validates the entry and is a no-op.
    before = log_path.read_bytes()
    assert main(argv) == 0
    assert log_path.read_bytes() == before


def test_append_preserves_retrospective_lines_verbatim(tmp_path):
    # A schema-1 and a schema-2 line already in the log survive an append
    # byte-for-byte: the old file bytes are an exact prefix of the new
    # file, with exactly one line appended.
    artifact = _golden("export_golden_artifact.json")
    artifact["fixtures"] = [artifact["fixtures"][0]]
    _reindex_artifact(artifact)
    validate_artifact(artifact)

    old_live_fixture = json.loads(
        json.dumps(artifact["fixtures"][0])
    )
    old_live_fixture["match_id"] = "old-live"
    old_live_fixture["scheduled_at"] = "2026-01-02T12:00:00"
    live_entry = build_entry(artifact, old_live_fixture)

    old_retro_fixture = json.loads(
        json.dumps(artifact["fixtures"][0])
    )
    old_retro_fixture["match_id"] = "old-retro"
    old_retro_fixture["scheduled_at"] = "2026-01-03T12:00:00"
    retro_entry = build_retrospective_entry(
        old_retro_fixture,
        logged_at="2026-12-18T12:00:00",
        model_version="retro-m",
        dataset_version="v1",
        cutoff="2026-01-02T00:00:00",
        provenance={"train_before": "2026-01-02"},
    )

    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True)
    log_path = version_dir / "forecast_log.jsonl"
    old_text = "".join(
        json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n"
        for entry in (live_entry, retro_entry)
    )
    log_path.write_text(old_text, encoding="utf-8")
    before = log_path.read_bytes()

    _write_predictions(tmp_path, artifact)
    assert main(["--version", "v1", "--output-dir", str(tmp_path)]) == 0

    after = log_path.read_bytes()
    assert after.startswith(before)
    new_lines = after[len(before):].decode("utf-8").splitlines()
    assert len(new_lines) == 1
    entries = read_log(log_path)
    assert entries[:2] == [live_entry, retro_entry]
    assert len(entries) == 3
