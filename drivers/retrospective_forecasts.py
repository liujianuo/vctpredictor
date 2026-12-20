"""P32 batch driver: retrospective per-match-day Champions forecasts.

For each match day of an event (default ``Valorant Champions 2026`` in
``world2026``) this driver builds a per-day dataset version in a scratch
work directory, trains the four fitted artifacts on data strictly before
that day (``--train-before <day>``), predicts every match of the day
with the 00:00 cutoff of that day via the P17b pending-placeholder path,
and appends the resulting schema-2 retrospective entries to the target
version's append-only forecast log. Finally it writes the committed
results archive covering every event match.

Design rules (P32 D1/D5):

- The feature cutoff and the training cutoff coincide at
  ``<day>T00:00:00``: features use only matches strictly before that
  instant and the model was trained on matches dated before ``<day>``.
- Work directory: ``--work-dir`` is required and must lie outside the
  repository root (never train into ``data/``). Per-day fits live under
  ``<work-dir>/<day>/`` with ``train_done.json`` markers, per-step logs
  under ``logs/`` and ``<source-version>/`` symlinks to the source tables,
  so a killed run can resume with the identical command.
- Resumable and idempotent: matches already in the log are skipped, a
  completed day's models are reused after verifying their sha256, the
  log is append-only and the archive is written only when its bytes
  change.
- No network: nothing here imports ``scraper/`` or ``requests`` and no
  trainer or predictor makes a network request.

P35 ``--reforecast``: with ``--days``, every match of the selected days
is re-predicted with the saved (sha256-verified) day models even if it
is already logged, and the new schema-2 retrospective entries are
appended to the log (the latest retrospective entry wins). A fresh
entry whose ``content_hash`` equals the latest retrospective entry for
the same match is not appended, so re-running a reforecast is a no-op
on the log when run at the same code commit (``content_hash`` covers
provenance, including ``code_commit``). ``--reforecast`` without
``--days`` is a usage error (exit 64).

P35b ``--model-form NAME`` (task 117): train and predict with a named
:data:`models._shared.MODEL_FORM_SPECS` form (or ``adopted`` for
:data:`models._shared.ADOPTED_MODEL_FORM`). The per-day pipeline becomes
``splits`` -> ``drivers.train_model_form --model-form <resolved>`` ->
ban/pick (each ``--multi-region``); the five model files checked and
sha'd are ordinal, temperature, ``model_form.json``, ban and pick;
``train_done.json`` records ``model_form`` and is reused only when that
matches; the ``model_version`` prefix is ``retro-<form>-...``; the
provenance gains a ``model_form`` key; and "already logged" means the
match has a schema-2 retrospective entry whose
``provenance.model_form.name`` equals the resolved name (so the old
entries do not count and a killed run resumes). The results archive is
still built from the generic logged set, so it stays byte-identical even
during a partial run; the summary counts and exit code use the
form-specific set. Without ``--model-form`` the driver behaves exactly
as before.

Task 123 ``--run-tag TAG``: an optional lowercase alphanumeric tag
(valid only together with ``--model-form``). When set, the day's
``model_version`` becomes
``retro-<form>-<tag>-<source-version>-<day>-<hash>``, the provenance
records ``run_tag``, resume/done matching requires both the form name
and the tag, and the day marker records and matches the tag too. The
results archive is still built from the generic retrospective set, so
it stays byte-identical. Without ``--run-tag`` behaviour is unchanged.

Exit codes: ``0`` when every event match has a retrospective entry (or
for ``--dry-run``); ``1`` when at least one event match was not logged
(errors are recorded as no-forecast notes and the archive is still
written); ``64`` for usage errors, ``--reforecast`` without ``--days``,
an unknown ``--model-form`` name, ``--run-tag`` without ``--model-form``
or with an invalid value, a dirty tree without ``--allow-dirty``, a
work dir inside the repo, or a bad ``--days`` value. Corrupt
logs/archives and missing source tables raise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from jsonschema.exceptions import ValidationError

from drivers import (
    append_forecast_log,
    evaluate,
    export_predictions,
    predict,
)
from evaluation import veto_evaluation
from models import _shared
from presentation import (
    contract,
    forecast_log,
    narrative,
    reshape,
    results_archive,
)
from utils import asof

logger = logging.getLogger(__name__)

# The repository root used as the trainers' working directory (so
# ``config.json`` resolves) and for the inside-the-repo work-dir guard.
REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SOURCE_VERSION = "world2026"
DEFAULT_SOURCE_DIR = "data"
DEFAULT_EVENT_NAME = "Valorant Champions 2026"
DEFAULT_TARGET_VERSION = "v1"
DEFAULT_TARGET_DIR = "data"

# The four fitted artifacts a day's training must produce, keyed by
# step name, inside ``<day-dir>/<source-version>/``.
MODEL_FILES = {
    "ordinal_logit": "ordinal_logit_model.json",
    "temperature_scaling": "temperature_scaling_model.json",
    "conditional_logit_ban": "conditional_logit_ban_model.json",
    "conditional_logit_pick": "conditional_logit_pick_model.json",
}

# The ordered per-day training pipeline: ``(step name, module,
# extra_args)``. ``{day}`` in an extra arg is formatted with the day.
TRAIN_STEPS = (
    ("splits", "drivers.splits", ("--train-before", "{day}")),
    ("ordinal_logit", "drivers.train_ordinal_logit", ()),
    ("temperature_scaling", "drivers.train_temperature_scaling", ()),
    (
        "conditional_logit_ban",
        "drivers.train_conditional_logit_ban",
        ("--multi-region",),
    ),
    (
        "conditional_logit_pick",
        "drivers.train_conditional_logit_pick",
        ("--multi-region",),
    ),
)

# The five fitted artifacts a model-form day's training must produce,
# keyed by step name, inside ``<day-dir>/<source-version>/`` (P35b).
MODEL_FORM_MODEL_FILES = {
    "ordinal_logit": "ordinal_logit_model.json",
    "temperature_scaling": "temperature_scaling_model.json",
    "model_form": "model_form.json",
    "conditional_logit_ban": "conditional_logit_ban_model.json",
    "conditional_logit_pick": "conditional_logit_pick_model.json",
}

# The ordered per-day training pipeline in model-form mode (P35b):
# ``(step name, module, extra_args)``. ``{day}`` and ``{model_form}``
# are formatted with the day and the resolved form name.
MODEL_FORM_TRAIN_STEPS = (
    ("splits", "drivers.splits", ("--train-before", "{day}")),
    (
        "model_form",
        "drivers.train_model_form",
        ("--model-form", "{model_form}"),
    ),
    (
        "conditional_logit_ban",
        "drivers.train_conditional_logit_ban",
        ("--multi-region",),
    ),
    (
        "conditional_logit_pick",
        "drivers.train_conditional_logit_pick",
        ("--multi-region",),
    ),
)

# Source tables that must exist for linking, and files excluded from
# the per-day links (generated artifacts and evaluation outputs).
_REQUIRED_SOURCE_FILES = (
    "matches.parquet",
    "maps.parquet",
    "veto_actions.parquet",
    "player_map_stats.parquet",
)
_EXCLUDED_SOURCE_NAMES = frozenset({
    "splits.parquet",
    "ordinal_bootstrap_replicates.json",
    "model_provenance.json",
    "model_form.json",
    "predictions.json",
    "training_set.json",
})

# Per-match predict failures that are recorded instead of aborting.
_PREDICT_ERRORS = export_predictions.PER_FIXTURE_ERRORS + (
    ValidationError,
)


class StepFailedError(RuntimeError):
    """Raised when one training subprocess exits nonzero.

    Attributes:
        step: The step name (module) that failed.
        returncode: The non-zero subprocess exit code.
        log_path: The per-step log file path.
    """

    def __init__(self, step: str, returncode: int, log_path) -> None:
        """Initialize the failure with step, code and log path.

        Args:
            step: The step name that failed.
            returncode: The subprocess exit code.
            log_path: The path to the step's log file.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.step = step
        self.returncode = int(returncode)
        self.log_path = Path(log_path)
        super().__init__(
            f"step {step} failed with exit code {returncode}; "
            f"see {self.log_path}"
        )


def _sha256_file(path) -> str:
    """Return the SHA-256 hex digest of a file's bytes.

    Args:
        path: The file path.

    Returns:
        The lowercase hexadecimal SHA-256 digest string.

    Raises:
        FileNotFoundError: If the file does not exist.
        OSError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path, obj) -> None:
    """Write a JSON object atomically with the repo's JSON formatting.

    Args:
        path: The destination file path; its parent is created.
        obj: The JSON-serializable object to write.

    Returns:
        None.

    Raises:
        TypeError: If ``obj`` is not JSON-serializable.
        OSError: If the file cannot be written or replaced.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    _write_text_atomic(path, text)


def _write_text_atomic(path, text: str) -> None:
    """Write text to a file atomically via a same-directory temp file.

    Args:
        path: The destination file path; its parent is created.
        text: The exact text to write.

    Returns:
        None.

    Raises:
        OSError: If the directory/temp file cannot be created or the
            ``os.replace`` fails.
    """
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
            handle.write(text)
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


def _write_text_atomic_if_changed(path, text: str) -> bool:
    """Write text atomically only when the existing bytes differ.

    Args:
        path: The destination file path.
        text: The new canonical text.

    Returns:
        ``True`` when the file was written, ``False`` when it already
        contained exactly ``text``.

    Raises:
        OSError: If the existing file cannot be read or the write
            fails.
    """
    path = Path(path)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    _write_text_atomic(path, text)
    return True


def load_failures(work_dir) -> dict[str, str]:
    """Load the persisted per-match failure notes from the work dir.

    Args:
        work_dir: The scratch work directory.

    Returns:
        The ``match_id -> reason`` mapping, or ``{}`` when
        ``<work_dir>/failures.json`` does not exist.

    Raises:
        ValueError: If the file is not valid JSON or not a JSON
            object.
        OSError: If the file exists but cannot be read.
    """
    path = Path(work_dir) / "failures.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(  # noqa: TRY004
            f"failures file {path} must contain a JSON object"
        )
    return {str(key): str(value) for key, value in raw.items()}


def match_days(matches_df, event_name) -> list[tuple[str, list[dict]]]:
    """Group an event's completed matches into per-match-day lists.

    Parses the raw ``date`` column through :func:`utils.asof`'s
    :func:`utils.asof.parse_date_column`, keys each day by
    ``parsed.date().isoformat()``, and returns days ascending. Within a
    day, matches are ordered by ``(parsed date, match_id)``.

    Args:
        matches_df: The source matches table.
        event_name: The event display name whose matches are grouped.

    Returns:
        A list of ``(day_iso, matches)`` tuples where each match dict
        has ``match_id``, ``event_name``, ``team1_id``, ``team2_id``,
        ``best_of``, ``scheduled_at`` (ISO seconds) and the optional
        ``series_stage`` (``None`` when the column is absent or the
        value is NA; M47.1d), with ids as strings.

    Raises:
        ValueError: If the event has zero completed rows.
        KeyError: If the table lacks a required column (from
            :func:`utils.asof.require_columns`).
    """
    asof.require_columns(
        matches_df,
        (
            "match_id",
            "event_name",
            "date",
            "team1_id",
            "team2_id",
            "best_of",
            "status",
        ),
        "matches_df",
    )
    is_event = matches_df["event_name"] == event_name
    is_completed = matches_df["status"] == "completed"
    selected = matches_df[is_event & is_completed]
    if len(selected) == 0:
        raise ValueError(
            f"event {event_name!r} has zero completed matches"
        )
    parsed_dates = asof.parse_date_column(selected["date"])
    rows: list[tuple[pd.Timestamp, str, dict]] = []
    for (_, row), parsed in zip(selected.iterrows(), parsed_dates):
        day = parsed.date().isoformat()
        if "series_stage" in matches_df.columns:
            raw_stage = row["series_stage"]
            series_stage = (
                None if pd.isna(raw_stage) else str(raw_stage)
            )
        else:
            series_stage = None
        rows.append(
            (
                parsed,
                day,
                {
                    "match_id": str(row["match_id"]),
                    "event_name": str(row["event_name"]),
                    "team1_id": str(row["team1_id"]),
                    "team2_id": str(row["team2_id"]),
                    "best_of": str(row["best_of"]),
                    "scheduled_at": parsed.isoformat(
                        timespec="seconds"
                    ),
                    "series_stage": series_stage,
                },
            )
        )
    rows.sort(key=lambda item: (item[0], item[2]["match_id"]))
    grouped: dict[str, list[dict]] = {}
    for _, day, match in rows:
        grouped.setdefault(day, []).append(match)
    return list(grouped.items())


def _linkable_source_files(source_version_dir) -> list[Path]:
    """Return the sorted source files linked into each per-day version.

    Args:
        source_version_dir: The source version directory.

    Returns:
        Sorted source file paths ending ``.parquet`` or ``.json``,
        excluding generated splits/models/provenance artifacts.

    Raises:
        FileNotFoundError: If one of the required source tables is
            missing.
    """
    source_dir = Path(source_version_dir)
    for name in _REQUIRED_SOURCE_FILES:
        if not (source_dir / name).is_file():
            raise FileNotFoundError(
                f"required source table missing: {source_dir / name}"
            )
    files: list[Path] = []
    for entry in sorted(source_dir.iterdir()):
        name = entry.name
        if not entry.is_file():
            continue
        if not name.endswith((".parquet", ".json")):
            continue
        if name in _EXCLUDED_SOURCE_NAMES:
            continue
        if name.endswith(("_model.json", "_report.json")):
            continue
        files.append(entry)
    return files


def link_source_tables(
    source_version_dir, dest_version_dir
) -> dict[str, str]:
    """Symlink the source tables into a per-day version directory.

    Links every regular linkable file (``.parquet``/``.json`` excluding
    generated artifacts) from ``source_version_dir`` into
    ``dest_version_dir``. Existing correct symlinks are kept; a stale
    non-symlink entry raises.

    Args:
        source_version_dir: The source version directory.
        dest_version_dir: The destination version directory to create.

    Returns:
        A ``{filename: sha256}`` mapping of the linked source files.

    Raises:
        FileNotFoundError: If a required source table is missing.
        ValueError: If a non-symlink file of the same name already
            exists in the destination.
        OSError: If a symlink or the destination directory cannot be
            created.
    """
    files = _linkable_source_files(source_version_dir)
    dest_dir = Path(dest_version_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for source in files:
        name = source.name
        link = dest_dir / name
        target = source.resolve()
        if link.is_symlink():
            if link.resolve() != target:
                link.unlink()
                link.symlink_to(target)
        elif link.exists():
            raise ValueError(
                f"stale non-symlink file {link} exists in the day "
                "version directory"
            )
        else:
            link.symlink_to(target)
        hashes[name] = _sha256_file(source)
    return hashes


def run_step(argv, log_file, cwd) -> float:
    """Run one training subprocess, appending its output to a log.

    Args:
        argv: The command argument list to execute.
        log_file: The per-step log file path (opened in append mode).
        cwd: The working directory (the repository root so
            ``config.json`` resolves).

    Returns:
        The wall-clock duration in seconds.

    Raises:
        StepFailedError: If the subprocess returns a nonzero code.
        OSError: If the log file cannot be opened or the subprocess
            cannot be started.
    """
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("a", encoding="utf-8") as handle:
        completed = subprocess.run(
            list(argv),
            cwd=str(cwd),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        step = (
            str(argv[2])
            if len(argv) > 2
            else " ".join(str(part) for part in argv)
        )
        raise StepFailedError(step, completed.returncode, log_path)
    return elapsed


def _check_leakage_guard(
    day: str, day_dir: Path, source_version: str
) -> tuple[int, str]:
    """Verify a day's train split contains only matches before the day.

    Args:
        day: The match day ISO string.
        day_dir: The per-day work directory.
        source_version: The source dataset version directory name.

    Returns:
        A ``(n_train_matches, train_max_date)`` tuple where
        ``train_max_date`` is the latest train match date as ISO
        seconds.

    Raises:
        ValueError: If the train split is empty, a train match id is
            missing from the linked matches table, or any train match
            is dated at or after ``day`` (00:00).
        KeyError: If the split or matches table lacks a required
            column.
    """
    version_dir = day_dir / source_version
    splits_df = pd.read_parquet(version_dir / "splits.parquet")
    matches_df = pd.read_parquet(version_dir / "matches.parquet")
    asof.require_columns(splits_df, ("match_id", "split"), "splits")
    asof.require_columns(matches_df, ("match_id", "date"), "matches")
    train_ids = {
        str(value)
        for value in splits_df.loc[
            splits_df["split"] == "train", "match_id"
        ].tolist()
    }
    if not train_ids:
        raise ValueError(
            f"leakage guard: train split for {day} is empty"
        )
    match_id_column = matches_df["match_id"].astype(str)
    selected = matches_df[match_id_column.isin(train_ids)]
    found_ids = set(selected["match_id"].astype(str))
    missing = sorted(train_ids - found_ids)
    if missing:
        raise ValueError(
            f"leakage guard: train match id(s) missing from matches: "
            f"{missing[:5]}"
        )
    parsed = asof.parse_date_column(selected["date"])
    cutoff = asof.parse_query_date(day)
    offending = parsed[parsed >= cutoff]
    if len(offending) > 0:
        raise ValueError(
            f"leakage guard: {len(offending)} train match(es) for {day} "
            "are dated on or after the day cutoff"
        )
    n_train_matches = len(selected)
    train_max_date = parsed.max().isoformat(timespec="seconds")
    return n_train_matches, train_max_date


def train_day(
    day, day_dir, source_version, *, model_form=None, run_tag=None
) -> dict:
    """Train (or reuse) one day's fitted artifacts.

    If ``<day_dir>/train_done.json`` exists, its ``model_form`` key
    matches the requested mode, its ``run_tag`` key (absent = ``None``)
    matches the requested tag and all recorded model files still exist
    with the recorded sha256, the recorded info dict is returned without
    retraining. Otherwise the pipeline steps run in order, the leakage
    guard and convergence guard are enforced, and a fresh
    ``train_done.json`` is written atomically. With ``model_form=None``
    this is exactly the historical four-model P32 pipeline; with a
    resolved form name it is the P35b five-file pipeline
    (:data:`MODEL_FORM_TRAIN_STEPS`, :data:`MODEL_FORM_MODEL_FILES`) and
    the marker gains a ``model_form`` key. A non-``None`` ``run_tag``
    adds a ``run_tag`` marker key.

    Args:
        day: The match day ISO string (also the ``--train-before``
            cutoff).
        day_dir: The per-day work directory.
        source_version: The source dataset version directory name.
        model_form: Optional resolved model-form name (keyword-only);
            ``None`` keeps the default mode.
        run_tag: Optional run discriminator tag (keyword-only); when
            set the marker records and must match it.

    Returns:
        The train-done info dict with ``day``, ``n_train_matches``,
        ``train_max_date``, ``model_sha256``, ``converged`` and
        ``step_seconds`` (plus ``model_form`` in form mode and
        ``run_tag`` when a tag is set).

    Raises:
        StepFailedError: If a training step exits nonzero (propagated
            from :func:`run_step`).
        ValueError: If the leakage guard fails, a model file is
            missing, or a model with a ``converged`` key reports false.
        OSError: If reading/writing work files fails.
    """
    day_dir = Path(day_dir)
    version_dir = day_dir / source_version
    marker = day_dir / "train_done.json"
    steps = (
        MODEL_FORM_TRAIN_STEPS if model_form is not None else TRAIN_STEPS
    )
    model_files = (
        MODEL_FORM_MODEL_FILES if model_form is not None else MODEL_FILES
    )
    if marker.exists():
        recorded = json.loads(marker.read_text(encoding="utf-8"))
        recorded_sha = (
            recorded.get("model_sha256", {})
            if isinstance(recorded, dict)
            else {}
        )
        all_match = (
            isinstance(recorded, dict)
            and recorded.get("model_form") == model_form
            and recorded.get("run_tag") == run_tag
        )
        if all_match:
            for name, filename in model_files.items():
                model_path = version_dir / filename
                expected = recorded_sha.get(name)
                if (
                    expected is None
                    or not model_path.is_file()
                    or _sha256_file(model_path) != expected
                ):
                    all_match = False
                    break
        if all_match:
            return recorded

    step_seconds: dict[str, float] = {}
    logs_dir = day_dir / "logs"
    for name, module, extra_args in steps:
        formatted = [
            arg.format(day=day, model_form=model_form)
            for arg in extra_args
        ]
        argv = [
            sys.executable,
            "-m",
            module,
            "--version",
            source_version,
            "--output-dir",
            str(day_dir),
            *formatted,
        ]
        step_seconds[name] = run_step(
            argv, logs_dir / f"{name}.log", REPO_ROOT
        )

    n_train_matches, train_max_date = _check_leakage_guard(
        day, day_dir, source_version
    )
    model_sha256: dict[str, str] = {}
    converged: dict[str, bool | None] = {}
    for name, filename in model_files.items():
        model_path = version_dir / filename
        if not model_path.is_file():
            raise ValueError(
                f"model file for {name} missing after training: "
                f"{model_path}"
            )
        data = json.loads(model_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "converged" in data:
            value = bool(data["converged"])
            converged[name] = value
            if not value:
                raise ValueError(
                    f"model {name} did not converge ({filename})"
                )
        else:
            converged[name] = None
        model_sha256[name] = _sha256_file(model_path)

    info = {
        "day": day,
        "n_train_matches": n_train_matches,
        "train_max_date": train_max_date,
        "model_sha256": model_sha256,
        "converged": converged,
        "step_seconds": step_seconds,
    }
    if model_form is not None:
        info["model_form"] = model_form
    if run_tag is not None:
        info["run_tag"] = run_tag
    _write_json_atomic(marker, info)
    return info


def git_state(repo_root, ignore_paths) -> tuple[str, bool]:
    """Return the repository HEAD sha and whether the tree is dirty.

    Runs ``git rev-parse HEAD`` and ``git status --porcelain
    --untracked-files=no``. Porcelain lines whose path is in
    ``ignore_paths`` (repo-relative) do not count as dirty.

    Args:
        repo_root: The repository root path.
        ignore_paths: Repo-relative paths to ignore in the dirty check.

    Returns:
        A ``(head_sha_or_unknown, dirty)`` tuple.

    Raises:
        Nothing; git failures degrade to ``("unknown", True)``.
    """
    root = Path(repo_root)
    ignore = {str(path) for path in ignore_paths}
    try:
        head_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        status_proc = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown", True
    head = "unknown"
    if head_proc.returncode == 0 and head_proc.stdout.strip():
        head = head_proc.stdout.strip()
    if status_proc.returncode != 0:
        return head, True
    for line in status_proc.stdout.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip() if len(line) > 3 else line.strip()
        if " -> " in path:
            path = path.split(" -> ")[-1].strip()
        path = path.strip('"')
        if path in ignore:
            continue
        return head, True
    return head, False


def model_version_for(
    source_version, day, model_sha256: dict, model_form=None,
    run_tag=None
) -> str:
    """Build the deterministic retrospective model version string.

    Args:
        source_version: The source dataset version name.
        day: The match day ISO string.
        model_sha256: The per-model sha256 mapping recorded for the
            day.
        model_form: Optional resolved model-form name; when set the
            returned prefix becomes ``retro-<model_form>-...``.
        run_tag: Optional run discriminator tag (requires
            ``model_form``); when set it is inserted after the form
            name.

    Returns:
        ``f"retro-{source_version}-{day}-{h[:12]}"`` in default mode,
        ``f"retro-{model_form}-{source_version}-{day}-{h[:12]}"`` in
        model-form mode, or
        ``f"retro-{model_form}-{run_tag}-{source_version}-{day}-{h[:12]}"``
        when a run tag is set, where ``h`` is the sha256 of the
        sorted-key JSON of ``model_sha256``.

    Raises:
        TypeError: If ``model_sha256`` is not JSON-serializable.
        ValueError: If ``run_tag`` is set without ``model_form``.
    """
    digest = hashlib.sha256(
        json.dumps(model_sha256, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if run_tag is not None:
        if model_form is None:
            raise ValueError("run_tag requires model_form")
        return (
            f"retro-{model_form}-{run_tag}-{source_version}-{day}-"
            f"{digest[:12]}"
        )
    if model_form is not None:
        return (
            f"retro-{model_form}-{source_version}-{day}-{digest[:12]}"
        )
    return f"retro-{source_version}-{day}-{digest[:12]}"


def form_retrospective_match_ids(
    entries, model_form, run_tag=None
) -> set[str]:
    """Return match ids with a retrospective entry for one form/tag.

    A match counts when the log holds a schema-2 retrospective entry
    whose ``provenance["model_form"]["name"]`` equals ``model_form``
    (P35b form-specific resume/done set), so the older default-mode
    entries do not count and a killed form-mode run resumes. When
    ``run_tag`` is set, the entry's ``provenance["run_tag"]`` must also
    equal it (tag-specific resume/done set), so untagged or
    differently-tagged entries do not count.

    Args:
        entries: The parsed forecast-log entries in file order.
        model_form: The resolved model-form name to match.
        run_tag: Optional run discriminator tag; ``None`` keeps the
            historical form-only matching.

    Returns:
        The set of matching ``match_id`` strings.

    Raises:
        KeyError: If a schema-2 entry lacks ``match_id`` or
            ``forecast_kind``.
    """
    ids: set[str] = set()
    for entry in entries:
        if (
            entry["log_schema"]
            == forecast_log.RETROSPECTIVE_LOG_SCHEMA
            and entry["forecast_kind"] == "retrospective"
        ):
            provenance = entry.get("provenance") or {}
            form_info = provenance.get("model_form") or {}
            if form_info.get("name") != model_form:
                continue
            if run_tag is not None and provenance.get("run_tag") != run_tag:
                continue
            ids.add(str(entry["match_id"]))
    return ids


def predict_day(
    day,
    matches,
    day_dir,
    *,
    source_version,
    team_names,
    thresholds,
    knobs,
    train_info,
    tables_sha256,
    code_commit,
    code_dirty,
    logged_at,
    model_form=None,
    run_tag=None,
) -> tuple[list[dict], dict[str, str]]:
    """Predict one day's matches and build retrospective log entries.

    Builds one :class:`drivers.predict.Predictor` for the day, calls
    :meth:`Predictor.predict` with the ``<day>T00:00:00`` as-of cutoff,
    the event name and the match's ``series_stage`` (M47.1d),
    assembles and validates each contract fixture,
    and builds a schema-2 retrospective entry with the exact provenance
    key set. Per-match failures in
    :data:`drivers.export_predictions.PER_FIXTURE_ERRORS` or
    ``jsonschema.ValidationError`` are logged and returned as notes.

    Args:
        day: The match day ISO string.
        matches: The day's match dicts (from :func:`match_days`).
        day_dir: The per-day work directory containing the fitted
            artifacts.
        source_version: The source dataset version name (keyword-only).
        team_names: The team-id -> display name map (keyword-only).
        thresholds: The narrative thresholds (keyword-only).
        knobs: The four-key predict knobs dict (keyword-only).
        train_info: The day's ``train_done`` info dict (keyword-only).
        tables_sha256: The linked-source sha256 mapping (keyword-only).
        code_commit: The git HEAD sha or ``"unknown"`` (keyword-only).
        code_dirty: Whether the working tree was dirty
            (keyword-only).
        logged_at: The day's naive UTC logging timestamp
            (keyword-only).
        model_form: Optional resolved model-form name (keyword-only);
            when set the model_version uses the form prefix and the
            provenance gains a ``model_form`` key.
        run_tag: Optional run discriminator tag (keyword-only, requires
            ``model_form``); when set the model_version carries the tag
            and the provenance gains a ``run_tag`` key.

    Returns:
        A ``(entries, failures)`` tuple: the schema-2 entry dicts in
        match order and the ``match_id -> reason`` dict for matches
        that failed (reasons prefixed ``"predict failed: "`` and
        truncated to 300 characters).

    Raises:
        ValueError: If the ``Predictor`` constructor rejects the day's
            artifacts, or if ``run_tag`` is set without ``model_form``
            (propagated from :func:`model_version_for`).
        TypeError / AttributeError: Programming errors propagate.
    """
    day_dir = Path(day_dir)
    cutoff = f"{day}T00:00:00"
    predictor = predict.Predictor(
        day_dir,
        source_version,
        n_samples=knobs["n_samples"],
        seed=knobs["seed"],
        ci_level=knobs["ci_level"],
    )
    model_version = model_version_for(
        source_version,
        day,
        train_info["model_sha256"],
        model_form=model_form,
        run_tag=run_tag,
    )
    provenance = {
        "generator": "drivers.retrospective_forecasts",
        "train_before": day,
        "features_as_of": cutoff,
        "source_version": source_version,
        "source_tables_sha256": tables_sha256,
        "code_commit": code_commit,
        "code_dirty": code_dirty,
        "model_sha256": train_info["model_sha256"],
        "n_train_matches": train_info["n_train_matches"],
        "train_max_date": train_info["train_max_date"],
        "bootstrap_intervals": False,
        "predict_knobs": knobs,
    }
    if model_form is not None:
        provenance["model_form"] = _shared.model_form_to_dict(model_form)
    if run_tag is not None:
        provenance["run_tag"] = run_tag
    entries: list[dict] = []
    failures: dict[str, str] = {}
    for match in matches:
        match_id = str(match["match_id"])
        try:
            best_of = str(match["best_of"])
            spec = export_predictions.FixtureSpec(
                match_id=match_id,
                event=str(match["event_name"]),
                scheduled_at=str(match["scheduled_at"]),
                best_of=best_of,
                best_of_int=export_predictions.BEST_OF_MAP_COUNT[
                    best_of
                ],
                team_a_id=str(match["team1_id"]),
                team_b_id=str(match["team2_id"]),
                series_stage=match.get("series_stage"),
            )
            result = predictor.predict(
                spec.team_a_id,
                spec.team_b_id,
                spec.best_of,
                None,
                cutoff,
                top_n=knobs["top_n"],
                event_name=spec.event,
                series_stage=spec.series_stage,
            )
            fixture = export_predictions.build_fixture(
                result, spec, team_names, thresholds=thresholds
            )
            artifact = export_predictions.build_artifact(
                [fixture],
                generated_at=logged_at,
                model_version=model_version,
                dataset_version=source_version,
                knobs=knobs,
                intervals_present=False,
            )
            contract.validate_artifact(artifact)
            entry = forecast_log.build_retrospective_entry(
                fixture,
                logged_at=logged_at,
                model_version=model_version,
                dataset_version=source_version,
                cutoff=cutoff,
                provenance=provenance,
            )
        except _PREDICT_ERRORS as exc:
            reason = (
                f"predict failed: {type(exc).__name__}: {exc}"
            )[:300]
            logger.error("match %s %s", match_id, reason)
            failures[match_id] = reason
            continue
        entries.append(entry)
    return entries, failures


def drop_unchanged_reforecasts(entries, new_entries) -> list[dict]:
    """Drop re-forecast entries unchanged from the latest one logged.

    In ``--reforecast`` mode an entry is kept only when its
    ``content_hash`` differs from the latest prior retrospective entry
    for the same ``match_id`` (file order, last wins, schema-2
    ``forecast_kind == "retrospective"``). A match with no prior
    retrospective entry is kept. Each dropped entry is logged at INFO
    level as ``"match <id>: reforecast unchanged (content_hash
    <hash>), not appended"``.

    Args:
        entries: The existing parsed forecast-log entries in file
            order.
        new_entries: The freshly built schema-2 retrospective entries.

    Returns:
        A new list holding the entries of ``new_entries`` that are not
        unchanged from the latest prior retrospective entry for their
        match.

    Raises:
        KeyError: If an existing schema-2 entry lacks ``match_id``,
            ``content_hash`` or ``forecast_kind``, or a new entry lacks
            ``match_id`` or ``content_hash``.
    """
    latest: dict[str, dict] = {}
    for entry in entries:
        if (
            entry["log_schema"]
            == forecast_log.RETROSPECTIVE_LOG_SCHEMA
            and entry["forecast_kind"] == "retrospective"
        ):
            latest[str(entry["match_id"])] = entry
    kept: list[dict] = []
    for entry in new_entries:
        match_id = str(entry["match_id"])
        previous = latest.get(match_id)
        if (
            previous is not None
            and previous["content_hash"] == entry["content_hash"]
        ):
            logger.info(
                "match %s: reforecast unchanged (content_hash %s), "
                "not appended",
                match_id,
                entry["content_hash"],
            )
            continue
        kept.append(entry)
    return kept


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the retrospective_forecasts command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` carrying ``source_version``,
        ``source_dir``, ``event_name``, ``target_version``,
        ``target_dir``, ``work_dir``, ``days``, ``dry_run``,
        ``reforecast``, ``allow_dirty``, ``model_form``, ``run_tag``,
        ``n_samples``, ``seed``, ``ci_level`` and ``top_n``.

    Raises:
        SystemExit: On invalid arguments (argparse behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Train per-match-day retrospective models and log schema-2 "
            "retrospective forecasts for an event."
        )
    )
    parser.add_argument(
        "--source-version",
        default=DEFAULT_SOURCE_VERSION,
        help=(
            "dataset version whose tables are trained/predicted on "
            f"(default: {DEFAULT_SOURCE_VERSION})"
        ),
    )
    parser.add_argument(
        "--source-dir",
        default=DEFAULT_SOURCE_DIR,
        help=(
            "parent directory of the source version subdirectory "
            f"(default: {DEFAULT_SOURCE_DIR})"
        ),
    )
    parser.add_argument(
        "--event-name",
        default=DEFAULT_EVENT_NAME,
        help=(
            "event whose matches are forecast "
            f"(default: {DEFAULT_EVENT_NAME})"
        ),
    )
    parser.add_argument(
        "--target-version",
        default=DEFAULT_TARGET_VERSION,
        help=(
            "version subdirectory receiving the log and archive "
            f"(default: {DEFAULT_TARGET_VERSION})"
        ),
    )
    parser.add_argument(
        "--target-dir",
        default=DEFAULT_TARGET_DIR,
        help=(
            "parent directory of the target version subdirectory "
            f"(default: {DEFAULT_TARGET_DIR})"
        ),
    )
    parser.add_argument(
        "--work-dir",
        required=True,
        help=(
            "scratch directory for per-day fits and logs; must lie "
            "outside the repository"
        ),
    )
    parser.add_argument(
        "--days",
        nargs="+",
        default=None,
        help=(
            "optional subset of event match days (YYYY-MM-DD); each "
            "must be a match day of the event"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "print the day plan (day, match ids, logged or pending) "
            "and exit without training"
        ),
    )
    parser.add_argument(
        "--reforecast",
        action="store_true",
        help=(
            "re-predict every match of --days even if already logged "
            "and append the new entries (the latest retrospective "
            "entry wins); requires --days"
        ),
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="permit a dirty git tree (tests/smoke only)",
    )
    parser.add_argument(
        "--model-form",
        default=None,
        help=(
            "train/predict with a MODEL_FORM_SPECS form, or 'adopted' "
            "for ADOPTED_MODEL_FORM"
        ),
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help=(
            "lowercase alphanumeric run tag; form-mode only, inserts "
            "the tag into model_version and provenance and scopes "
            "resume to the tag"
        ),
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=predict.DEFAULT_N_SAMPLES,
        help=(
            "M29 veto sequences sampled per predict call "
            f"(default: {predict.DEFAULT_N_SAMPLES})"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=predict.DEFAULT_SEED,
        help=(
            "per-call rng seed "
            f"(default: {predict.DEFAULT_SEED})"
        ),
    )
    parser.add_argument(
        "--ci-level",
        type=float,
        default=predict.DEFAULT_CI_LEVEL,
        help=(
            "interval/spread level in (0, 1) "
            f"(default: {predict.DEFAULT_CI_LEVEL})"
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=predict.DEFAULT_TOP_N,
        help=(
            "highest-probability veto sequences in top_vetos "
            f"(default: {predict.DEFAULT_TOP_N})"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the retrospective forecast batch end to end.

    Validates arguments and the work-dir/git cleanliness guards, loads
    the source matches/maps/veto tables, groups the event's matches by
    day, skips already-logged days, trains/predicts each pending day,
    appends new schema-2 entries atomically, writes the results archive
    for every event match and logs a summary line. With ``--reforecast``
    (which requires ``--days``) every match of the selected days is
    pending even when already logged; unchanged re-forecasts (same
    ``content_hash`` as the latest retrospective entry) are dropped, so
    the appended log keeps the old lines and the newest entry wins. With
    ``--model-form`` the model-form pipeline is used and the done/exit
    sets are form-specific while the archive notes stay generic. With
    ``--run-tag`` (requires ``--model-form``) the tag scopes the
    done/exit set, model_version and provenance as well.

    Args:
        argv: The argument list to parse; ``None`` means
            ``sys.argv[1:]``.

    Returns:
        ``0`` when every event match has a retrospective entry (or for
        ``--dry-run``); ``1`` when at least one event match still has
        no entry; ``64`` for a usage/dirty-tree/bad-days/work-dir error
        or an invalid ``--run-tag``/``--model-form`` combination.

    Raises:
        ValueError: If the forecast log or archive is malformed.
        FileNotFoundError: If a source table is missing.
        OSError: If work/target files cannot be written.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    started = time.perf_counter()
    if args.reforecast and args.days is None:
        logger.error("--reforecast requires --days")
        return 64
    model_form = None
    if args.model_form is not None:
        from drivers import train_model_form

        try:
            model_form = train_model_form.resolve_model_form(
                args.model_form
            )
        except ValueError as exc:
            logger.error("%s", exc)
            return 64
    if args.run_tag is not None:
        if model_form is None:
            logger.error("--run-tag requires --model-form")
            return 64
        if re.fullmatch(r"[a-z0-9]+", args.run_tag) is None:
            logger.error(
                "--run-tag must match ^[a-z0-9]+$, got %r", args.run_tag
            )
            return 64
    repo_root = REPO_ROOT
    work_dir = Path(args.work_dir).resolve()
    resolved_root = repo_root.resolve()
    if work_dir == resolved_root or resolved_root in work_dir.parents:
        logger.error(
            "work-dir %s lies inside the repository %s; choose a "
            "scratch directory outside the repo",
            work_dir,
            resolved_root,
        )
        return 64

    source_dir = Path(args.source_dir)
    target_dir = Path(args.target_dir)
    source_version_dir = source_dir / args.source_version
    target_version_dir = target_dir / args.target_version
    log_path = (
        target_version_dir
        / append_forecast_log.FORECAST_LOG_FILENAME
    )
    archive_path = (
        target_version_dir / results_archive.ARCHIVE_FILENAME
    )
    predictions_path = (
        target_version_dir / export_predictions.ARTIFACT_FILENAME
    )
    ignore_paths: set[str] = set()
    for path in (log_path, archive_path, predictions_path):
        try:
            ignore_paths.add(
                path.resolve().relative_to(resolved_root).as_posix()
            )
        except ValueError:
            pass
    code_commit, code_dirty = git_state(repo_root, ignore_paths)
    if code_dirty and not args.allow_dirty:
        logger.error(
            "working tree is dirty; commit changes or pass "
            "--allow-dirty (HEAD=%s)",
            code_commit,
        )
        return 64

    source_matches = evaluate.load_matches_table(
        source_dir, args.source_version
    )
    source_maps = evaluate.load_maps_table(
        source_dir, args.source_version
    )
    source_veto = evaluate.load_veto_actions_table(
        source_dir, args.source_version
    )
    all_days = match_days(source_matches, args.event_name)
    day_map = dict(all_days)
    if args.days is not None:
        for raw_day in args.days:
            if raw_day not in day_map:
                logger.error(
                    "day %s is not a completed match day of %s",
                    raw_day,
                    args.event_name,
                )
                return 64
        requested = set(args.days)
        selected_days = [
            (day, matches)
            for day, matches in all_days
            if day in requested
        ]
    else:
        selected_days = all_days

    entries = forecast_log.read_log(log_path)
    if model_form is not None:
        done = form_retrospective_match_ids(
            entries, model_form, run_tag=args.run_tag
        )
    else:
        done = forecast_log.retrospective_match_ids(entries)
    if args.dry_run:
        for day, day_matches in selected_days:
            ids = [match["match_id"] for match in day_matches]
            if args.reforecast:
                status = "reforecast"
            elif all(mid in done for mid in ids):
                status = "logged"
            else:
                status = "pending"
            print(f"{day}\t{status}\t{','.join(ids)}")
        return 0

    team_names = reshape.build_team_name_map(source_matches)
    thresholds = narrative.load_thresholds()
    failures = load_failures(work_dir)
    knobs = {
        "n_samples": args.n_samples,
        "seed": args.seed,
        "ci_level": args.ci_level,
        "top_n": args.top_n,
    }
    source_files = _linkable_source_files(source_version_dir)
    tables_sha256 = {
        path.name: _sha256_file(path) for path in source_files
    }
    all_event_matches = [
        match for _, day_matches in all_days for match in day_matches
    ]
    all_event_ids = {
        str(match["match_id"]) for match in all_event_matches
    }
    archive_source = {
        "version": args.source_version,
        "event_names": [args.event_name],
        "tables_sha256": {
            name: tables_sha256[name]
            for name in (
                "matches.parquet",
                "maps.parquet",
                "veto_actions.parquet",
            )
        },
    }

    skipped_days = 0
    trained_days = 0
    failed_days = 0
    logged_this_run = 0
    for day, day_matches in selected_days:
        pending = (
            day_matches
            if args.reforecast
            else [
                match
                for match in day_matches
                if match["match_id"] not in done
            ]
        )
        if not pending:
            logger.info(
                "day %s: all %d match(es) already logged, skipped",
                day,
                len(day_matches),
            )
            skipped_days += 1
            continue
        day_dir = work_dir / day
        try:
            link_source_tables(
                source_version_dir, day_dir / args.source_version
            )
            train_info = train_day(
                day,
                day_dir,
                args.source_version,
                model_form=model_form,
                run_tag=args.run_tag,
            )
        except (StepFailedError, ValueError) as exc:
            reason = f"training failed for {day}: {exc}"
            logger.error("day %s: %s", day, reason)
            failed_days += 1
            for match in pending:
                failures[str(match["match_id"])] = reason
            _write_json_atomic(work_dir / "failures.json", failures)
            continue
        trained_days += 1
        trained_seconds = sum(
            float(value)
            for value in train_info.get(
                "step_seconds", {}
            ).values()
        )
        logged_at = (
            datetime.now(timezone.utc)  # noqa: UP017 — 3.10 parity
            .replace(tzinfo=None)
            .isoformat(timespec="seconds")
        )
        new_entries, day_failures = predict_day(
            day,
            pending,
            day_dir,
            source_version=args.source_version,
            team_names=team_names,
            thresholds=thresholds,
            knobs=knobs,
            train_info=train_info,
            tables_sha256=tables_sha256,
            code_commit=code_commit,
            code_dirty=bool(code_dirty),
            logged_at=logged_at,
            model_form=model_form,
            run_tag=args.run_tag,
        )
        if args.reforecast:
            new_entries = drop_unchanged_reforecasts(
                entries, new_entries
            )
        if new_entries:
            existing_text = ""
            if log_path.exists():
                existing_text = log_path.read_text(encoding="utf-8")
            append_forecast_log.write_log_atomic(
                log_path, existing_text, new_entries
            )
            entries = forecast_log.read_log(log_path)
            if model_form is not None:
                done = form_retrospective_match_ids(
                    entries, model_form, run_tag=args.run_tag
                )
            else:
                done = forecast_log.retrospective_match_ids(entries)
            logged_this_run += len(new_entries)
        for match_id in list(failures):
            if match_id in done:
                failures.pop(match_id, None)
        failures.update(day_failures)
        _write_json_atomic(work_dir / "failures.json", failures)
        logger.info(
            "day %s: trained in %.0fs, logged %d, failed %d",
            day,
            trained_seconds,
            len(new_entries),
            len(day_failures),
        )

    final_entries = forecast_log.read_log(log_path)
    final_done = forecast_log.retrospective_match_ids(final_entries)
    if model_form is not None:
        count_done = form_retrospective_match_ids(
            final_entries, model_form, run_tag=args.run_tag
        )
    else:
        count_done = final_done
    derived_tags = veto_evaluation.derive_veto_tag_team_ids(
        source_veto, source_matches
    )
    abbreviation_to_id = {
        match_id: mapping
        for match_id, mapping in derived_tags.items()
        if match_id in all_event_ids
    }
    no_forecast_notes: dict[str, str] = {}
    for match in all_event_matches:
        match_id = str(match["match_id"])
        if match_id not in final_done:
            no_forecast_notes[match_id] = failures.get(
                match_id, "not yet run"
            )
    payload = results_archive.build_archive_payload(
        source_matches,
        source_maps,
        source_veto,
        abbreviation_to_id,
        match_ids=sorted(all_event_ids),
        source=archive_source,
        no_forecast_notes=no_forecast_notes,
    )
    archive_text = results_archive.serialize_archive(payload)
    _write_text_atomic_if_changed(archive_path, archive_text)

    total_logged = len(all_event_ids & count_done)
    no_forecast = len(all_event_ids) - total_logged
    elapsed = time.perf_counter() - started
    logger.info(
        "retrospective forecasts: days=%d skipped=%d trained=%d "
        "failed_days=%d logged=%d total_logged=%d/%d "
        "no_forecast=%d model_form=%s run_tag=%s elapsed=%.0fs",
        len(selected_days),
        skipped_days,
        trained_days,
        failed_days,
        logged_this_run,
        total_logged,
        len(all_event_ids),
        no_forecast,
        model_form,
        args.run_tag,
        elapsed,
    )
    return 1 if no_forecast > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
