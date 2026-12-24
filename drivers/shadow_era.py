"""M45 era_d00 shadow driver: train and forecast the 2027 shadow arm.

The shadow model is trained exactly like the live model
(``train_model_form --model-form adopted`` on ``world``, same cold-start
priors and same train split) except for
``MapScopePolicy("era", 0.0)``. It is never shown on the site. This
driver has two subcommands:

- ``train``: pairing by construction. The live
  ``<version>/training_set.json`` sidecar and the current raw match-id
  hash must agree; then a ``shadow_provenance.json`` up-to-date check
  skips work when every live/shadow file hash, the live training-set
  hash and the era-config hash still match. Otherwise it generates
  ``splits.parquet`` in-process when absent, runs
  ``train_model_form.main(..., "--map-scope", "era:0", "--artifact-dir",
  tmp)`` into a temporary directory, validates the artifacts (policy
  exactly ``era/0.0``, converged, ``n_train``/``feature_names`` equal
  to live), replaces the three shadow JSONs into the shadow directory,
  and writes ``shadow_provenance.json`` atomically last.
- ``forecast``: reads and contract-validates the site
  ``predictions.json``; checks the provenance pairing (any mismatch or
  absent provenance is a WARNING no-op); builds the additive
  ``predict.make_map_scorer`` over the live directory and the shadow
  directory with the shared ``export_predictions.predictor_inputs``
  (with the flat-prior fallback), then scores both arms on every map
  of each fixture's scheduled-era pool. The live arm is checked against
  the artifact's logged greedy per-map probabilities. Entries are
  appended to the append-only ``shadow_log.jsonl`` only when the
  ``match_id`` is new or its latest ``content_hash`` differs. A3
  ``ConfigError`` fixtures are skipped with a WARNING; the shadow never
  blocks or alters the live refresh. ``--max-seconds`` bounds the
  fixture scheduling loop.

Files under the shadow directory (default
``<output-dir>/shadow_era_d00``): ``ordinal_logit_model.json``,
``temperature_scaling_model.json``, ``model_form.json``,
``shadow_provenance.json`` and ``shadow_log.jsonl``.

Exit codes: ``0`` on success, a no-op or a handled skip (always with an
INFO/WARNING log line naming the reason); ``2`` on a usage error; any
other failure propagates (``train`` validation failures return ``1``
after removing the temporary directory and leaving the old shadow
files untouched). If ``GITHUB_STEP_SUMMARY`` is set, each subcommand
appends one summary line; this driver never writes ``GITHUB_OUTPUT``.

The pre-registered 2027 comparison constants live in
:data:`PREREGISTERED_READ` (the read itself happens in a later task);
see README section 14.x and task 153's plan section 4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from drivers import (
    check_training_set,
    cold_start_priors,
    evaluate,
    export_predictions,
    model_provenance,
    predict,
    train_model_form,
)
from drivers import splits as splits_driver
from features.map_win_rate import MapScopePolicy
from models import ordinal_logit
from presentation import contract
from utils import config as config_mod
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The shadow arm name and its fixed map-scope policy (identical to the
# "era_d00" entry of drivers.tune_temporal_policy.MAP_SCOPE_GRID).
ARM = "era_d00"
SHADOW_POLICY = MapScopePolicy("era", 0.0)

# Default shadow directory name under --output-dir.
SHADOW_DIR_NAME = "shadow_era_d00"

# Prefix of the temporary training directory created under the shadow
# directory's parent by ``tempfile.mkdtemp``.
TRAIN_TMP_PREFIX = "shadow_era_d00_train."

# The shadow directory's file names.
ORDINAL_FILENAME = "ordinal_logit_model.json"
TEMPERATURE_FILENAME = "temperature_scaling_model.json"
MODEL_FORM_FILENAME = "model_form.json"
PROVENANCE_FILENAME = "shadow_provenance.json"
LOG_FILENAME = "shadow_log.jsonl"
ARTIFACT_FILES = (
    ORDINAL_FILENAME,
    TEMPERATURE_FILENAME,
    MODEL_FORM_FILENAME,
)

SCHEMA_VERSION = 1
LOG_SCHEMA = 1
DEFAULT_MAX_SECONDS = 600

# The tracked config.json path whose "eras" list defines the era hash
# and the forecast-time era guard.
CONFIG_PATH = config_mod.DEFAULT_CONFIG_PATH

# The pre-registered 2027 comparison protocol (written 2026-12-24,
# before any 2027 data exists). The read itself is NOT part of task
# 153; later tasks implement the two looks. The shadow driver never
# computes losses (no-peeking guard).
PREREGISTERED_READ = {
    "written": "2026-12-24",
    "arms": ("live", "era_d00"),
    "delta": "mean(era_d00) - mean(live)",
    "primary_metric": "map_log_loss",
    "secondary_metric": "map_rps",
    "bootstrap": {
        "paired": True,
        "unit": "match",
        "draws": 10000,
        "seed": 2027,
        "interval": "percentile",
        "confidence_level": 95.0,
    },
    "looks": {
        "look1": {
            "cutoff": "2027-04-01T00:00:00",
            "read_on_or_after": "2027-04-08",
            "min_units": 150,
            "percentile": 99.8,
            "early_pass": {
                "delta_ll_lt": 0.0,
                "delta_ll_percentile_lt": 0.0,
                "delta_rps_le": 0.0,
            },
        },
        "look2": {
            "cutoff": "2027-09-01T00:00:00",
            "read_on_or_after": "2027-09-08",
            "pass": {
                "H1": {
                    "delta_ll_lt": 0.0,
                    "delta_ll_ci95_high_lt": 0.0,
                },
                "H2": {"delta_rps_le": 0.0},
            },
        },
    },
    "validity_gates": {
        "era_rule_exclusion_max_fraction": 0.10,
        "parity_mismatch_max_fraction": 0.01,
    },
    "overall_one_sided_alpha": 0.026,
}


def _file_sha256(path) -> str:
    """Return the lowercase hex SHA-256 of a file's raw bytes.

    Args:
        path: The file path to hash.

    Returns:
        The SHA-256 hex digest string.

    Raises:
        FileNotFoundError: If the file does not exist (propagated from
            the read).
        OSError: On another read failure (propagated).
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _file_sha256_or_none(path):
    """Return a file's raw-bytes SHA-256, or ``None`` when unreadable.

    Args:
        path: The file path to hash.

    Returns:
        The SHA-256 hex digest string, or ``None`` when the file is
        missing or cannot be read.

    Raises:
        Nothing; read errors are swallowed for pairing comparisons.
    """
    try:
        return _file_sha256(path)
    except OSError:
        return None


def _era_config_sha256(config_path=None) -> str:
    """Hash the tracked config.json ``eras`` list canonically.

    Computes ``sha256(json.dumps(config["eras"], sort_keys=True,
    separators=(",", ":")))`` from the raw config file.

    Args:
        config_path: Optional config path override; ``None`` uses
            :data:`CONFIG_PATH`.

    Returns:
        The lowercase hex SHA-256 digest string.

    Raises:
        FileNotFoundError: If the config file is missing (propagated).
        KeyError: If the config lacks the ``eras`` key.
        ValueError: If the file is not valid JSON (propagated).
    """
    path = CONFIG_PATH if config_path is None else Path(config_path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    canonical = json.dumps(
        raw["eras"], sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_era_config():
    """Load the tracked era configuration.

    Args:
        Nothing.

    Returns:
        The validated :class:`utils.config.Config`.

    Raises:
        ConfigError: If the config fails validation (propagated).
        OSError / ValueError: On file-read or JSON errors (propagated).
    """
    return config_mod.load_config(CONFIG_PATH)


def _trained_at_now() -> str:
    """Return the current naive UTC timestamp in ISO seconds.

    Args:
        Nothing.

    Returns:
        The naive UTC ISO-8601 timestamp string with second precision.

    Raises:
        Nothing.
    """
    # timezone.utc (not 3.11+'s UTC) keeps Python 3.10 parity.
    now = datetime.now(timezone.utc).replace(  # noqa: UP017
        tzinfo=None, microsecond=0
    )
    return now.isoformat(timespec="seconds")


def _write_json_atomic(path, obj) -> None:
    """Write one JSON object atomically with a fsynced temp file.

    Args:
        path: The destination path.
        obj: The JSON-serializable object to write.

    Returns:
        Nothing.

    Raises:
        OSError: If the directory cannot be created, the temp file
            cannot be written, or ``os.replace`` fails.
        TypeError: If ``obj`` is not JSON-serializable (propagated).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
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


def _append_summary(line: str) -> None:
    """Append one summary line to GITHUB_STEP_SUMMARY when set.

    Args:
        line: The single summary line to append (a newline is added).

    Returns:
        Nothing.

    Raises:
        Nothing; the summary write is best-effort and never fails the
            driver.
    """
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError as exc:
        logger.warning(
            "shadow era_d00: could not write step summary (%s)", exc
        )


def _load_provenance(path):
    """Read shadow_provenance.json softly.

    Args:
        path: The provenance file path.

    Returns:
        The parsed dict, or ``None`` when the file is missing,
        unreadable, malformed JSON, or not a JSON object.

    Raises:
        Nothing; expected read/parse failures return ``None``.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _live_training_set_sha256(output_dir, version: str):
    """Read the live training-set sidecar's match-id SHA-256.

    Args:
        output_dir: The parent directory holding the version directory.
        version: The dataset version subdirectory name.

    Returns:
        The sidecar's ``sha256`` match-id digest, or ``None`` when the
        sidecar is missing or malformed.

    Raises:
        Nothing; read/parse failures return ``None`` for pairing.
    """
    path = Path(output_dir) / version / "training_set.json"
    try:
        sidecar = check_training_set.read_sidecar(path)
    except (OSError, ValueError, KeyError):
        return None
    if sidecar is None:
        return None
    return sidecar.get("sha256")


def _provenance_current(
    provenance: dict,
    output_dir,
    version: str,
    shadow_dir,
    live_training_sha,
    era_sha: str,
) -> bool:
    """Check every provenance pairing hash against the current files.

    Args:
        provenance: The parsed shadow provenance dict.
        output_dir: The parent directory holding the live version.
        version: The live dataset version subdirectory name.
        shadow_dir: The flat shadow model directory.
        live_training_sha: The current live training-set SHA-256 (or
            ``None`` when unavailable).
        era_sha: The current era-config SHA-256.

    Returns:
        ``True`` only when all live/shadow file hashes, the live
        training-set hash and the era-config hash match exactly.

    Raises:
        Nothing; missing files compare as ``None`` and fail the check.
    """
    output_dir = Path(output_dir)
    live_dir = output_dir / version
    shadow_dir = Path(shadow_dir)
    expected = {
        "live_ordinal_sha256": _file_sha256_or_none(
            live_dir / ORDINAL_FILENAME
        ),
        "live_temperature_sha256": _file_sha256_or_none(
            live_dir / TEMPERATURE_FILENAME
        ),
        "live_model_form_sha256": _file_sha256_or_none(
            live_dir / MODEL_FORM_FILENAME
        ),
        "live_training_set_sha256": live_training_sha,
        "era_config_sha256": era_sha,
        "shadow_ordinal_sha256": _file_sha256_or_none(
            shadow_dir / ORDINAL_FILENAME
        ),
        "shadow_temperature_sha256": _file_sha256_or_none(
            shadow_dir / TEMPERATURE_FILENAME
        ),
        "shadow_model_form_sha256": _file_sha256_or_none(
            shadow_dir / MODEL_FORM_FILENAME
        ),
    }
    for key, current in expected.items():
        if current is None or provenance.get(key) != current:
            return False
    return True


def _validate_artifact_dir(artifact_dir, output_dir, version: str) -> None:
    """Refuse an artifact directory that resolves to the live model dir.

    Args:
        artifact_dir: The candidate artifact directory.
        output_dir: The parent directory holding the live version.
        version: The live dataset version subdirectory name.

    Returns:
        Nothing.

    Raises:
        ValueError: If ``artifact_dir`` resolves to
            ``<output_dir>/<version>`` (which would overwrite the live
            model artifacts).
    """
    live_dir = (Path(output_dir) / version).resolve()
    target = Path(artifact_dir).resolve()
    if target == live_dir:
        raise ValueError(
            f"--artifact-dir {artifact_dir} resolves to the live model "
            f"directory {live_dir}; refusing to overwrite live models"
        )


def _validate_shadow_artifacts(
    tmp_dir, output_dir, version: str, pms_df
):
    """Validate freshly trained shadow artifacts against the live ones.

    Args:
        tmp_dir: The temporary flat directory holding the three new
            artifacts.
        output_dir: The parent directory holding the live version.
        version: The live dataset version subdirectory name.
        pms_df: The loaded ``player_map_stats`` table.

    Returns:
        A ``(shadow_model, shadow_artifact)`` tuple where
        ``shadow_model`` is the decoded
        :class:`models.ordinal_logit.OrdinalLogitModel` and
        ``shadow_artifact`` is the validated ``model_form.json`` dict.

    Raises:
        ValueError: If ``model_form.json`` is absent, if its policy is
            not exactly ``era/0.0``, if the model did not converge, if
            ``n_train`` or ``feature_names`` differ from the live
            ordinal artifact, or if the model/feature validation fails.
        FileNotFoundError: If an expected artifact file is missing.
        KeyError: If an artifact lacks a required key.
    """
    tmp_dir = Path(tmp_dir)
    shadow_artifact = evaluate.load_model_form_artifact(
        tmp_dir.parent, tmp_dir.name
    )
    if shadow_artifact is None:
        raise ValueError("shadow artifacts lack model_form.json")
    policy = evaluate.model_form_map_scope_policy(shadow_artifact)
    if policy != SHADOW_POLICY:
        raise ValueError(
            f"shadow model_form.json policy is {policy!r}, expected "
            f"{SHADOW_POLICY!r}"
        )
    model_fn = evaluate.model_form_model_fn_from_dir(tmp_dir, pms_df)
    if model_fn is None:
        raise ValueError("shadow model directory lacks model_form.json")
    with open(tmp_dir / ORDINAL_FILENAME, encoding="utf-8") as handle:
        shadow_model = ordinal_logit.from_dict(json.load(handle))
    if shadow_model.converged is not True:
        raise ValueError("shadow model did not converge")
    live_path = (
        Path(output_dir) / version / ORDINAL_FILENAME
    )
    with open(live_path, encoding="utf-8") as handle:
        live_model = ordinal_logit.from_dict(json.load(handle))
    if shadow_model.n_train != live_model.n_train:
        raise ValueError(
            f"shadow n_train {shadow_model.n_train} differs from live "
            f"{live_model.n_train}"
        )
    if tuple(shadow_model.feature_names) != tuple(
        live_model.feature_names
    ):
        raise ValueError(
            "shadow feature_names differ from the live model's"
        )
    return shadow_model, shadow_artifact


def _read_shadow_log(path) -> list[dict]:
    """Read and validate an existing shadow log line by line.

    Args:
        path: The shadow log path.

    Returns:
        The parsed entry dicts in file order.

    Raises:
        ValueError: If any line is not a JSON object, naming the
            1-based line number; malformed logs are never repaired.
        OSError: If the file cannot be read.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    entries: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        try:
            parsed = json.loads(line)
        except ValueError as exc:
            raise ValueError(
                f"{path}: line {lineno}: malformed shadow log entry "
                f"({exc})"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(  # noqa: TRY004 - ValueError contract
                f"{path}: line {lineno}: entry must be a JSON object"
            )
        entries.append(parsed)
    return entries


def _shadow_content_hash(entry: dict) -> str:
    """Compute the canonical content hash of one shadow entry.

    Hashes canonical JSON over every field except ``as_of``,
    ``logged_at`` and ``content_hash``, with both arms' probabilities
    rounded to 12 decimals (M54 noise rule).

    Args:
        entry: The shadow entry dict (without or with
            ``content_hash``).

    Returns:
        The lowercase hex SHA-256 digest string.

    Raises:
        TypeError: If the payload is not JSON-serializable.
    """
    payload = {
        key: value
        for key, value in entry.items()
        if key not in ("as_of", "logged_at", "content_hash")
    }
    arms = payload.get("arms")
    if isinstance(arms, dict):
        rounded = {}
        for arm, per_map in arms.items():
            rounded[arm] = {
                map_name: [
                    round(float(value), 12) for value in probs
                ]
                for map_name, probs in per_map.items()
            }
        payload["arms"] = rounded
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_shadow_log_atomic(
    path, existing_text: str, new_entries: list[dict]
) -> None:
    """Append serialized shadow entries atomically and append-only.

    Uses the ``drivers.append_forecast_log.write_log_atomic`` technique:
    a temp file in the same directory, flush + fsync, then
    ``os.replace``. Asserts the old bytes are a prefix of the new file.

    Args:
        path: The destination shadow log path.
        existing_text: The exact current bytes of the log as text (``""``
            when absent).
        new_entries: The non-empty list of entry dicts to append.

    Returns:
        Nothing.

    Raises:
        AssertionError: If the old bytes are not a prefix of the new
            content (append-only violation).
        TypeError: If an entry is not JSON-serializable.
        OSError: If the directory/temp file cannot be created or
            ``os.replace`` fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [
        json.dumps(entry, sort_keys=True, ensure_ascii=False)
        for entry in new_entries
    ]
    content = existing_text
    if content and not content.endswith("\n"):
        content += "\n"
    content += "\n".join(serialized) + "\n"
    old_bytes = existing_text.encode("utf-8")
    new_bytes = content.encode("utf-8")
    assert new_bytes.startswith(old_bytes), (
        "shadow log write would not preserve existing bytes"
    )
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(content)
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


def _shadow_dir_from_args(args) -> Path:
    """Resolve the shadow directory from CLI arguments.

    Args:
        args: The parsed argparse namespace.

    Returns:
        The explicit ``--shadow-dir`` path or
        ``<output-dir>/shadow_era_d00``.

    Raises:
        Nothing.
    """
    if getattr(args, "shadow_dir", None):
        return Path(args.shadow_dir)
    return Path(args.output_dir) / SHADOW_DIR_NAME


def _remove_stale_train_dirs(parent: Path) -> int:
    """Remove stale shadow train temp directories under a parent.

    Args:
        parent: Directory that may contain entries whose name starts
            with :data:`TRAIN_TMP_PREFIX`.

    Returns:
        The number of stale directories removed; ``0`` when ``parent``
        is not a directory. Only real directories (not files and not
        symlinks) matching the prefix are removed.

    Raises:
        OSError: Propagated from ``Path.iterdir``.
    """
    if not parent.is_dir():
        return 0
    removed = 0
    for entry in sorted(parent.iterdir()):
        if not entry.name.startswith(TRAIN_TMP_PREFIX):
            continue
        if not entry.is_dir() or entry.is_symlink():
            continue
        shutil.rmtree(entry, ignore_errors=True)
        logger.info(
            "shadow era_d00: removed stale train temp dir %s", entry
        )
        removed += 1
    return removed


def _run_train(args) -> int:
    """Run the ``train`` subcommand end to end.

    Args:
        args: The parsed argparse namespace (``version``,
            ``output_dir``, ``shadow_dir``).

    Returns:
        ``0`` on success, a no-op or a handled skip; ``1`` when shadow
        artifact validation fails.

    Raises:
        ValueError: If an artifact directory would overwrite the live
            model directory, or a required live artifact is missing.
        FileNotFoundError: If a required table/artifact is missing.
        OSError / KeyError / TypeError: Propagated from I/O or
            artifact parsing.
    """
    output_dir = Path(args.output_dir)
    version = args.version
    shadow_dir = _shadow_dir_from_args(args)
    _validate_artifact_dir(shadow_dir, output_dir, version)

    sidecar = check_training_set.read_sidecar(
        output_dir / version / "training_set.json"
    )
    raw_matches = evaluate.load_matches_table(output_dir, version)
    current_sha = check_training_set.match_ids_sha256(
        check_training_set.current_match_ids(raw_matches)
    )
    if sidecar is None or sidecar.get("sha256") != current_sha:
        logger.warning(
            "shadow era_d00: tables differ from the live training set; "
            "skipping without writing"
        )
        _append_summary(
            "shadow era_d00 train: skipped (tables differ from the live "
            "training set)"
        )
        return 0
    live_training_sha = sidecar["sha256"]
    era_sha = _era_config_sha256()
    provenance_path = shadow_dir / PROVENANCE_FILENAME
    provenance = _load_provenance(provenance_path)
    if provenance is not None and _provenance_current(
        provenance,
        output_dir,
        version,
        shadow_dir,
        live_training_sha,
        era_sha,
    ):
        logger.info("shadow era d00: up to date")
        _append_summary("shadow era_d00 train: up to date")
        return 0

    live_model_form = evaluate.load_model_form_artifact(
        output_dir, version
    )
    if live_model_form is None:
        raise ValueError(
            f"live model_form.json is missing under {output_dir}/{version}"
        )
    live_model_version = model_provenance.read_model_version(
        output_dir, version
    )
    splits_path = output_dir / version / "splits.parquet"
    if not splits_path.exists():
        rc = splits_driver.main(
            [
                "--version",
                version,
                "--output-dir",
                str(output_dir),
            ]
        )
        if rc != 0:
            raise RuntimeError(f"drivers.splits.main exited {rc}")

    shadow_dir.parent.mkdir(parents=True, exist_ok=True)
    _remove_stale_train_dirs(shadow_dir.parent)
    tmp = Path(
        tempfile.mkdtemp(
            prefix=TRAIN_TMP_PREFIX,
            dir=str(shadow_dir.parent),
        )
    )
    try:
        _validate_artifact_dir(tmp, output_dir, version)
        rc = train_model_form.main(
            [
                "--version",
                version,
                "--output-dir",
                str(output_dir),
                "--model-form",
                "adopted",
                "--map-scope",
                "era:0",
                "--artifact-dir",
                str(tmp),
            ]
        )
        if rc != 0:
            raise RuntimeError(f"drivers.train_model_form.main exited {rc}")
        pms_df = evaluate.load_player_map_stats_table(
            output_dir, version
        )
        try:
            shadow_model, _shadow_artifact = (
                _validate_shadow_artifacts(
                    tmp, output_dir, version, pms_df
                )
            )
        except Exception as exc:  # noqa: BLE001 - validation failure path
            logger.warning(
                "shadow era_d00: trained artifact validation failed "
                "(%s: %s); keeping old shadow files",
                type(exc).__name__,
                exc,
            )
            _append_summary(
                "shadow era_d00 train: validation failed; old files kept"
            )
            shutil.rmtree(tmp, ignore_errors=True)
            tmp = None
            return 1
        feature_matches = evaluate.load_feature_matches_table(
            output_dir, version
        )
        maps_df = evaluate.load_maps_table(output_dir, version)
        ratings = cold_start_priors.in_corpus_initial_ratings_soft(
            feature_matches,
            maps_df,
            pms_df,
            output_dir / "tier2",
            context="shadow_era",
        )
        cold_start_priors_count = len(ratings or {})
        shadow_dir.mkdir(parents=True, exist_ok=True)
        for name in ARTIFACT_FILES:
            os.replace(tmp / name, shadow_dir / name)
        shutil.rmtree(tmp, ignore_errors=True)
        tmp = None
        provenance = {
            "schema": SCHEMA_VERSION,
            "artifact": "shadow_provenance",
            "arm": ARM,
            "map_scope_policy": {
                "scope": SHADOW_POLICY.scope,
                "discount": float(SHADOW_POLICY.discount),
            },
            "model_form": live_model_form["model_form"]["name"],
            "live_model_version": live_model_version,
            "live_ordinal_sha256": _file_sha256(
                output_dir / version / ORDINAL_FILENAME
            ),
            "live_temperature_sha256": _file_sha256(
                output_dir / version / TEMPERATURE_FILENAME
            ),
            "live_model_form_sha256": _file_sha256(
                output_dir / version / MODEL_FORM_FILENAME
            ),
            "live_training_set_sha256": live_training_sha,
            "era_config_sha256": era_sha,
            "shadow_ordinal_sha256": _file_sha256(
                shadow_dir / ORDINAL_FILENAME
            ),
            "shadow_temperature_sha256": _file_sha256(
                shadow_dir / TEMPERATURE_FILENAME
            ),
            "shadow_model_form_sha256": _file_sha256(
                shadow_dir / MODEL_FORM_FILENAME
            ),
            "n_train": int(shadow_model.n_train),
            "converged": bool(shadow_model.converged),
            "cold_start_priors_count": cold_start_priors_count,
            "trained_at": _trained_at_now(),
        }
        _write_json_atomic(provenance_path, provenance)
        logger.info(
            "shadow era_d00: trained on %d maps (converged=%s, "
            "cold_start_priors=%d)",
            shadow_model.n_train,
            shadow_model.converged,
            cold_start_priors_count,
        )
        _append_summary("shadow era_d00 train: trained")
        return 0
    finally:
        if tmp is not None and tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def _build_scorer(
    output_dir, version: str, shadow_dir, pre_debut_entries,
    cold_start_priors_map,
):
    """Build the two-arm map scorer with the flat-prior fallback.

    Args:
        output_dir: The parent directory holding the live version.
        version: The live dataset version subdirectory name.
        shadow_dir: The flat shadow model directory.
        pre_debut_entries: The loaded pre-debut entries, or ``None``.
        cold_start_priors_map: The loaded cold-start priors mapping, or
            ``None``.

    Returns:
        A ``(scorer, cold_start_priors_used)`` pair: the callable from
        :func:`drivers.predict.make_map_scorer` and whether the cold
        start priors ended up in effect.

    Raises:
        ValueError: If the live or shadow arm directory lacks
            ``model_form.json``, or the artifact/policy validation
            fails without a priors-only cause.
        TypeError: Propagated from the artifact loaders for malformed
            input types.
        FileNotFoundError: If a required table/artifact is missing.
        KeyError: If a table/artifact lacks a required column/key.
    """
    model_dirs = {
        "live": Path(output_dir) / version,
        ARM: Path(shadow_dir),
    }
    kwargs: dict[str, object] = {}
    if pre_debut_entries is not None:
        kwargs["pre_debut_entries"] = pre_debut_entries
    if cold_start_priors_map is not None:
        kwargs["cold_start_priors"] = cold_start_priors_map
    try:
        scorer = predict.make_map_scorer(
            output_dir, version, model_dirs, **kwargs
        )
    except (ValueError, TypeError) as exc:
        if cold_start_priors_map is None:
            raise
        logger.warning(
            "shadow era_d00: scorer construction with cold-start priors "
            "failed (%s); reconstructing without priors (flat default)",
            exc,
        )
        retry_kwargs = dict(kwargs)
        retry_kwargs.pop("cold_start_priors", None)
        scorer = predict.make_map_scorer(
            output_dir, version, model_dirs, **retry_kwargs
        )
        return scorer, False
    return scorer, cold_start_priors_map is not None


def _build_shadow_entry(
    fixture: dict,
    as_of: str,
    as_of_era,
    scheduled_era,
    era_sha: str,
    live_model_version: str,
    dataset_version: str,
    provenance_sha: str,
    cold_start_priors_used: bool,
    pool: list[str],
    scored: dict,
    parity_checked: int,
    parity_mismatched: int,
) -> dict:
    """Build one shadow log entry (log_schema 1).

    Args:
        fixture: The contract-validated predictions.json fixture dict.
        as_of: The artifact's ``generated_at`` string.
        as_of_era: The resolved as-of :class:`utils.config.Era`.
        scheduled_era: The resolved scheduled-at
            :class:`utils.config.Era`.
        era_sha: The current era-config SHA-256.
        live_model_version: The live model version string.
        dataset_version: The live dataset version string.
        provenance_sha: The shadow provenance file's SHA-256.
        cold_start_priors_used: Whether cold-start priors were in
            effect.
        pool: The scheduled-era pool list in config order.
        scored: The two-arm scorer result mapping.
        parity_checked: Number of greedy maps checked against the live
            artifact.
        parity_mismatched: Number of parity mismatches.

    Returns:
        The JSON-serializable shadow entry dict including
        ``content_hash``.

    Raises:
        KeyError: If ``fixture`` lacks a required field or ``scored``
            lacks an arm/map.
        TypeError: If a probability cannot be coerced to float.
    """
    live_arm = {
        map_name: [float(value) for value in probs]
        for map_name, probs in scored["live"]
    }
    era_arm = {
        map_name: [float(value) for value in probs]
        for map_name, probs in scored[ARM]
    }
    entry = {
        "log_schema": LOG_SCHEMA,
        "kind": "shadow_era_d00",
        "match_id": fixture["match_id"],
        "event": fixture["event"],
        "scheduled_at": fixture["scheduled_at"],
        "team_a_id": fixture["team_a"]["id"],
        "team_b_id": fixture["team_b"]["id"],
        "best_of": fixture["best_of"],
        "as_of": as_of,
        "logged_at": as_of,
        "as_of_era": {
            "name": as_of_era.name,
            "start": as_of_era.start.isoformat(),
        },
        "scheduled_era": {
            "name": scheduled_era.name,
            "start": scheduled_era.start.isoformat(),
        },
        "era_config_sha256": era_sha,
        "live_model_version": live_model_version,
        "dataset_version": dataset_version,
        "shadow_provenance_sha256": provenance_sha,
        "cold_start_priors_used": bool(cold_start_priors_used),
        "pool": list(pool),
        "arms": {"live": live_arm, ARM: era_arm},
        "live_parity": {
            "checked": int(parity_checked),
            "mismatched": int(parity_mismatched),
        },
    }
    entry["content_hash"] = _shadow_content_hash(entry)
    return entry


def _run_forecast(args) -> int:
    """Run the ``forecast`` subcommand end to end.

    Args:
        args: The parsed argparse namespace (``version``,
            ``site_version``, ``output_dir``, ``shadow_dir``,
            ``max_seconds``).

    Returns:
        ``0`` on success, a no-op or a handled skip.

    Raises:
        FileNotFoundError: If the site predictions artifact is missing
            (propagated).
        ValueError: If the predictions artifact is malformed or fails
            contract validation, if the existing shadow log is
            malformed, or if the artifact's generated_at is unparseable
            (propagated).
        OSError / KeyError / TypeError: Propagated from table reads,
            artifact parsing or the log write.
    """
    output_dir = Path(args.output_dir)
    version = args.version
    site_version = (
        args.site_version
        if getattr(args, "site_version", None)
        else version
    )
    shadow_dir = _shadow_dir_from_args(args)
    predictions_path = (
        output_dir / site_version / "predictions.json"
    )
    artifact = json.loads(predictions_path.read_text(encoding="utf-8"))
    contract.validate_artifact(artifact)
    as_of = artifact["generated_at"]
    fixtures = list(artifact["fixtures"])
    if not fixtures:
        logger.info(
            "shadow era_d00: predictions.json has zero fixtures; no-op"
        )
        _append_summary(
            "shadow era_d00 forecast: 0 fixtures, 0 appended, "
            "0 skipped, parity 0/0"
        )
        return 0

    provenance_path = shadow_dir / PROVENANCE_FILENAME
    provenance = _load_provenance(provenance_path)
    if provenance is None:
        logger.warning(
            "shadow era_d00: shadow stale/absent (%s missing or "
            "malformed); appending nothing",
            provenance_path,
        )
        _append_summary(
            "shadow era_d00 forecast: shadow stale/absent; nothing "
            "appended"
        )
        return 0
    live_training_sha = _live_training_set_sha256(output_dir, version)
    try:
        era_sha = _era_config_sha256()
    except (OSError, KeyError, ValueError):
        era_sha = ""
    paired = _provenance_current(
        provenance,
        output_dir,
        version,
        shadow_dir,
        live_training_sha,
        era_sha,
    )
    if not paired:
        logger.warning(
            "shadow era_d00: shadow stale/absent (provenance pairing "
            "mismatch); appending nothing"
        )
        _append_summary(
            "shadow era_d00 forecast: shadow stale/absent; nothing "
            "appended"
        )
        return 0

    pre_debut_entries, cold_start_priors_map = (
        export_predictions.predictor_inputs(output_dir, version)
    )
    scorer, cold_start_priors_used = _build_scorer(
        output_dir,
        version,
        shadow_dir,
        pre_debut_entries,
        cold_start_priors_map,
    )
    era_config = _load_era_config()
    as_of_dt = datetime.fromisoformat(as_of)
    provenance_sha = _file_sha256(provenance_path)
    live_model_version = model_provenance.read_model_version(
        output_dir, version
    )
    dataset_version = artifact.get("dataset_version", version)

    log_path = shadow_dir / LOG_FILENAME
    existing_text = ""
    existing_entries: list[dict] = []
    if log_path.exists():
        existing_text = log_path.read_text(encoding="utf-8")
        existing_entries = _read_shadow_log(log_path)

    sorted_fixtures = sorted(
        fixtures,
        key=lambda item: (
            str(item.get("scheduled_at", "")),
            str(item.get("match_id", "")),
        ),
    )
    started = time.monotonic()
    new_entries: list[dict] = []
    appended = 0
    skipped = 0
    total_checked = 0
    total_mismatched = 0
    for index, fixture in enumerate(sorted_fixtures):
        if (
            index > 0
            and (time.monotonic() - started) >= args.max_seconds
        ):
            left = len(sorted_fixtures) - index
            logger.warning(
                "shadow era_d00: time budget %.1fs reached; %d "
                "fixture(s) left unscheduled",
                float(args.max_seconds),
                left,
            )
            skipped += left
            break
        try:
            scheduled_at = fixture["scheduled_at"]
            scheduled_dt = datetime.fromisoformat(scheduled_at)
            as_of_era = era_config.era_as_of(as_of_dt)
            scheduled_era = era_config.era_as_of(scheduled_dt)
            pool = list(scheduled_era.map_pool)
            scored = scorer(
                fixture["team_a"]["id"],
                fixture["team_b"]["id"],
                fixture["best_of"],
                pool,
                as_of,
                event_name=fixture["event"],
            )
            live_by_map = dict(scored["live"])
            parity_checked = 0
            parity_mismatched = 0
            for per_map in fixture["overall"]["per_map"]:
                parity_checked += 1
                logged = tuple(
                    float(value) for value in per_map["probabilities"]
                )
                got = live_by_map.get(per_map["map_name"])
                if got is None or tuple(
                    float(value) for value in got
                ) != logged:
                    parity_mismatched += 1
            if parity_mismatched:
                logger.warning(
                    "shadow era_d00: fixture %s live parity mismatch "
                    "%d/%d",
                    fixture["match_id"],
                    parity_mismatched,
                    parity_checked,
                )
            entry = _build_shadow_entry(
                fixture,
                as_of,
                as_of_era,
                scheduled_era,
                provenance["era_config_sha256"],
                live_model_version,
                dataset_version,
                provenance_sha,
                cold_start_priors_used,
                pool,
                scored,
                parity_checked,
                parity_mismatched,
            )
        except (ValueError, KeyError, config_mod.ConfigError) as exc:
            logger.warning(
                "shadow era_d00: fixture %s skipped (%s: %s)",
                fixture.get("match_id"),
                type(exc).__name__,
                exc,
            )
            skipped += 1
            continue
        total_checked += parity_checked
        total_mismatched += parity_mismatched
        prior = [
            existing
            for existing in existing_entries + new_entries
            if existing.get("match_id") == entry["match_id"]
        ]
        if prior and prior[-1].get("content_hash") == entry["content_hash"]:
            continue
        new_entries.append(entry)
        appended += 1

    if new_entries:
        _write_shadow_log_atomic(log_path, existing_text, new_entries)
    matched = total_checked - total_mismatched
    summary = (
        f"shadow {ARM} forecast: {len(fixtures)} fixtures, "
        f"{appended} appended, {skipped} skipped, "
        f"parity {matched}/{total_checked}"
    )
    logger.info(summary)
    _append_summary(summary)
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the shadow_era.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``subcommand`` in
        ``{"train", "forecast"}``, ``version`` (default ``"v1"``),
        ``output_dir`` (default ``data``), ``shadow_dir`` (default
        ``None`` meaning ``<output-dir>/shadow_era_d00``), and for
        ``forecast`` also ``site_version`` (default ``None`` meaning
        ``version``) and ``max_seconds`` (default ``600``, int).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behaviour), including a negative ``--max-seconds``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Train or forecast the M45 era_d00 shadow arm (never "
            "displayed; never alters live outputs)."
        )
    )
    subparsers = parser.add_subparsers(
        dest="subcommand", required=True
    )
    train = subparsers.add_parser(
        "train", help="train the shadow arm in lock-step with live"
    )
    train.add_argument(
        "--version", default="v1", help="dataset version (default: v1)"
    )
    train.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="parent directory the live version lives under (default: data)",
    )
    train.add_argument(
        "--shadow-dir",
        default=None,
        help=(
            "shadow directory (default: "
            "<output-dir>/shadow_era_d00)"
        ),
    )
    forecast = subparsers.add_parser(
        "forecast", help="score both arms on every scheduled-era pool map"
    )
    forecast.add_argument(
        "--version", default="v1", help="dataset version (default: v1)"
    )
    forecast.add_argument(
        "--site-version",
        default=None,
        help=(
            "site directory holding predictions.json (default: "
            "--version)"
        ),
    )
    forecast.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="parent directory (default: data)",
    )
    forecast.add_argument(
        "--shadow-dir",
        default=None,
        help=(
            "shadow directory (default: "
            "<output-dir>/shadow_era_d00)"
        ),
    )
    forecast.add_argument(
        "--max-seconds",
        type=int,
        default=DEFAULT_MAX_SECONDS,
        help="soft wall-clock cap on fixture scheduling (default: 600)",
    )
    args = parser.parse_args(argv)
    if (
        args.subcommand == "forecast"
        and args.max_seconds < 0
    ):
        parser.error("--max-seconds must be >= 0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run one shadow_era subcommand end to end.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` on success, a no-op or a handled skip; ``2`` on a usage
        error (argparse); ``1`` when ``train`` artifact validation
        fails; otherwise the return code of the invoked subcommand.

    Raises:
        FileNotFoundError: If a required table or artifact is missing
            (propagated).
        ValueError: If an artifact/config/log is malformed or
            validation fails (propagated where not handled).
        KeyError / TypeError / OSError: Propagated from loaders,
            artifact decoding or file I/O.
        ConfigError: Propagated where not caught by a per-fixture
            forecast guard.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.subcommand == "train":
        return _run_train(args)
    return _run_forecast(args)


if __name__ == "__main__":
    sys.exit(main())
