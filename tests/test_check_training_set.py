"""Tests for ``drivers/check_training_set.py`` (P31, D2/D3).

Synthetic: each test writes a minimal ``matches.parquet`` (just a
``match_id`` column) and/or a ``training_set.json`` into ``tmp_path`` and
drives the real driver ``main``. No real ``data/`` tables and no network.
"""

import json
import logging

import pandas as pd
import pytest

from drivers.check_training_set import (
    TRAINING_SET_FILENAME,
    build_sidecar,
    main,
)

logger_name = "drivers.check_training_set"


def _write_matches(tmp_path, match_ids, version="v1"):
    """Write a minimal ``matches.parquet`` with a ``match_id`` column.

    Args:
        tmp_path: The pytest temporary directory.
        match_ids: The iterable of match id values to write (any type;
            converted to strings).
        version: The dataset version subdirectory name.

    Returns:
        None.

    Raises:
        OSError: If the parquet file cannot be written.
    """
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"match_id": [str(m) for m in match_ids]}).to_parquet(
        version_dir / "matches.parquet", index=False
    )


def _write_sidecar(tmp_path, sidecar, version="v1"):
    """Write a ``training_set.json`` sidecar dict into ``tmp_path``.

    Args:
        tmp_path: The pytest temporary directory.
        sidecar: The sidecar dict to write.
        version: The dataset version subdirectory name.

    Returns:
        None.

    Raises:
        OSError: If the file cannot be written.
    """
    version_dir = tmp_path / version
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / TRAINING_SET_FILENAME).write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _argv(subcommand, tmp_path):
    """Build the driver argv for a subcommand against ``tmp_path``.

    Args:
        subcommand: ``"check"`` or ``"stamp"``.
        tmp_path: The pytest temporary directory used as ``--output-dir``.

    Returns:
        A list of argv strings.

    Raises:
        Nothing.
    """
    return [subcommand, "--version", "v1", "--output-dir", str(tmp_path)]


def test_check_sidecar_missing_returns_0(tmp_path):
    # No sidecar means "retrain needed" (first run), exit 0.
    _write_matches(tmp_path, ["a", "b"])
    assert main(_argv("check", tmp_path)) == 0


def test_check_new_match_returns_0(tmp_path, caplog):
    # One id not in the sidecar triggers a retrain, exit 0, n_new=1.
    caplog.set_level(logging.INFO, logger=logger_name)
    _write_matches(tmp_path, ["a", "b"])
    _write_sidecar(tmp_path, build_sidecar(["a"], "2026-01-01T00:00:00"))
    assert main(_argv("check", tmp_path)) == 0
    assert "n_new=1" in caplog.text


def test_check_identical_returns_10(tmp_path):
    # Identical ids are up to date, exit 10.
    _write_matches(tmp_path, ["a", "b"])
    _write_sidecar(tmp_path, build_sidecar(["a", "b"], "2026-01-01T00:00:00"))
    assert main(_argv("check", tmp_path)) == 10


def test_check_subset_returns_10_with_warning(tmp_path, caplog):
    # A strict subset is up to date (exit 10), with a WARNING about the
    # disappeared id.
    caplog.set_level(logging.WARNING, logger=logger_name)
    _write_matches(tmp_path, ["a"])
    _write_sidecar(tmp_path, build_sidecar(["a", "b"], "2026-01-01T00:00:00"))
    assert main(_argv("check", tmp_path)) == 10
    assert "disappeared" in caplog.text


def test_check_missing_matches_returns_2(tmp_path):
    # No matches.parquet -> exit 2.
    assert main(_argv("check", tmp_path)) == 2


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.update({"extra": 1}),
        lambda s: s.update({"sha256": "deadbeef"}),
        lambda s: s.update({"n_matches": 99}),
    ],
)
def test_check_malformed_sidecar_raises(tmp_path, mutate):
    # An extra key, a bad sha256 or an n_matches mismatch all raise.
    _write_matches(tmp_path, ["a"])
    sidecar = build_sidecar(["a"], "2026-01-01T00:00:00")
    mutate(sidecar)
    _write_sidecar(tmp_path, sidecar)
    with pytest.raises(ValueError):
        main(_argv("check", tmp_path))


def test_stamp_writes_sorted_ids_and_sha(tmp_path):
    # stamp sorts + dedupes ids, writes a correct sha256, and leaves no
    # temp files; re-stamping is deterministic apart from stamped_at.
    _write_matches(tmp_path, ["b", "a", "b"])
    assert main(_argv("stamp", tmp_path)) == 0

    version_dir = tmp_path / "v1"
    sidecar = json.loads(
        (version_dir / TRAINING_SET_FILENAME).read_text(encoding="utf-8")
    )
    assert sidecar["match_ids"] == ["a", "b"]
    assert sidecar["n_matches"] == 2
    assert sidecar["sha256"] == build_sidecar(
        ["a", "b"], sidecar["stamped_at"]
    )["sha256"]
    assert not [p for p in version_dir.iterdir() if p.suffix == ".tmp"]

    first = sidecar
    assert main(_argv("stamp", tmp_path)) == 0
    second = json.loads(
        (version_dir / TRAINING_SET_FILENAME).read_text(encoding="utf-8")
    )
    assert second["match_ids"] == first["match_ids"]
    assert second["n_matches"] == first["n_matches"]
    assert second["sha256"] == first["sha256"]
