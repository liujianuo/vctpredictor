"""Command-line evaluation of four-way outcome models (roadmap M19).

Thin command-line wrapper around :mod:`evaluation.harness`, which owns
the pure scoring/calibration logic. This module adds only the
CLI/IO glue: argument parsing (:func:`parse_args`), the model-name to
factory registry (:data:`MODEL_REGISTRY`), loading the input tables
(:func:`load_matches_table` / :func:`load_maps_table` /
:func:`load_labels_table` / :func:`load_splits_table` /
:func:`load_player_map_stats_table`), writing the
two evaluation artifacts (:func:`write_predictions_table` /
:func:`write_report`), and the :func:`main` entry point.

For the evaluation semantics — held-out split choice, the generic
model interface, metric definitions, and calibration conventions — see
:mod:`evaluation.harness`'s module docstring.

Artifacts written per run (scoped by dataset version and model name so
re-running with a different model does not clobber the previous one):

- ``data/<version>/eval_predictions_<model>.parquet`` — one row per
  held-out map: the identifying columns, the true ``outcome_ordinal``,
  the four predicted probabilities, and the per-map
  ``rps``/``log_loss``/``marginal_correct`` scores.
- ``data/<version>/eval_report_<model>.json`` — the report dict from
  :func:`evaluation.harness.build_evaluation_report`, written with
  ``json.dumps(..., indent=2, sort_keys=True)`` the same way
  ``materialize.py`` writes its ``report.json``. When the model is
  ``ordinal_logit_temperature`` and the ``model_form.json`` sidecar is
  present, the report also carries the top-level provenance key
  ``map_model_form`` with the sidecar's ``model_form.name`` (the
  design the report describes); without the sidecar the key is absent.

Exit codes:

- ``0`` — always. The hard failures are raises instead, mirroring
  ``splits.py``/``labels.py``'s raise-for-invariant-break doctrine: an
  empty held-out set, an invalid ``--model`` value (rejected by
  argparse ``choices=``), or a model whose output cannot be scored all
  propagate as exceptions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import identity_keys
from evaluation import harness
from features import elo, map_win_rate
from models import _shared, multinomial_logit, ordinal_logit, temperature_scaling
from utils.table_io import DEFAULT_OUTPUT_DIR, write_parquet

logger = logging.getLogger(__name__)

# A model factory: given the dataset location, return the ready-to-call
# model function. Stateless models (like the M18 baseline) ignore the
# arguments and return a constant callable; stateful fitted models (like
# M20's ordinal logit) load their artifact and any extra tables from
# ``<output_dir>/<version>`` and return a closure over them. M20+ models
# add an entry here rather than changing the harness itself.
ModelFactory = Callable[[Path, str], harness.ModelFn]

# The model-form sidecar artifact filename (P35b, task 117): written only
# by ``drivers/train_model_form.py``. Its presence switches the
# temperature factory to the extended-feature serving path; its absence
# keeps the historical 13-feature path (v1 has no such file).
MODEL_FORM_FILENAME = "model_form.json"

# Optional model_form.json key carrying a MapScopePolicy dict
# ({"scope": str, "discount": float}); written only for a
# policy-bearing form so the live artifact bytes are unchanged (M45).
MODEL_FORM_MAP_SCOPE_KEY = "map_scope_policy"

# The model-form bootstrap-replicates artifact filename (M52, task 135):
# written by ``drivers/train_bootstrap_replicates.py`` in model-form
# mode. Optional; its absence is the soft no-interval case.
MODEL_FORM_REPLICATES_FILENAME = "model_form_bootstrap_replicates.json"


@dataclass(frozen=True)
class ModelFormReplicatesLoad:
    """Result of loading a model-form bootstrap-replicates artifact.

    Attributes:
        status: One of ``"absent"`` (no file), ``"stale"`` (present but
            the base fingerprint differs from the files on disk) or
            ``"ok"`` (loaded and fingerprint-matching).
        replicates: The loaded replicate models, non-empty only when
            ``status == "ok"``.

    Returns:
        Nothing (a frozen dataclass instance constructed by
        :func:`load_model_form_replicates`).

    Raises:
        Nothing (a frozen dataclass with no validation).
    """

    status: str
    replicates: tuple[ordinal_logit.OrdinalLogitModel, ...] = ()


def _canonical_json_sha256(path: Path) -> str:
    """Return the SHA-256 over a JSON file's canonical serialization.

    Reads the JSON document, re-serializes it with
    ``json.dumps(obj, sort_keys=True, separators=(",", ":"))`` and
    hashes the UTF-8 bytes. Whitespace and line endings do not affect
    the digest.

    Args:
        path: The JSON file to hash.

    Returns:
        The lowercase hex SHA-256 digest.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not valid JSON.
        OSError: On another read failure.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def model_form_base_fingerprint(model_dir: Path) -> dict[str, str]:
    """Hash the three base model files a model-form version is served from.

    Args:
        model_dir: The version directory holding
            ``ordinal_logit_model.json``,
            ``temperature_scaling_model.json`` and ``model_form.json``.

    Returns:
        A dict mapping each file name to its canonical-JSON SHA-256
            hex digest.

    Raises:
        FileNotFoundError: If any of the three files is missing.
        ValueError: If any file is not valid JSON.
        OSError: On another read failure.
    """
    model_dir = Path(model_dir)
    names = (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        MODEL_FORM_FILENAME,
    )
    return {
        name: _canonical_json_sha256(model_dir / name) for name in names
    }


def load_model_form_replicates(
    output_dir: Path, version: str
) -> ModelFormReplicatesLoad:
    """Load a model-form replicates artifact, classifying its status.

    Returns ``status="absent"`` when
    ``<output_dir>/<version>/model_form_bootstrap_replicates.json`` does
    not exist. Otherwise validates the top-level schema-1 shape; when
    the stored ``base_fingerprint`` differs from the fingerprint of the
    three base files on disk it returns ``status="stale"`` without
    decoding the replicate models (soft suppression). The fingerprint
    check runs before the sidecar ``model_form`` name check, so a
    retrain to a different form (which changes ``model_form.json`` and
    therefore the fingerprint) is stale rather than an error. When the
    fingerprint matches, the stored ``model_form`` name must equal the
    sidecar's and every replicate is decoded with feature names equal
    to the sidecar's ``feature_names``; success returns ``status="ok"``
    with the replicate models.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g.
            ``"world"``).

    Returns:
        A :class:`ModelFormReplicatesLoad` with ``status`` in
            ``{"absent", "stale", "ok"}`` and the decoded replicates
            when ``"ok"``.

    Raises:
        ValueError: If the file exists but is malformed (bad JSON,
            wrong ``artifact``/``schema``, missing required keys, the
            sidecar is absent), or if the fingerprint matches and the
            stored ``model_form`` name differs from the sidecar's or a
            replicate's feature names differ from the sidecar's.
        FileNotFoundError: If the file exists with a matching
            fingerprint but a base model file or the sidecar is missing.
        OSError: On another read failure.
    """
    path = (
        Path(output_dir) / version / MODEL_FORM_REPLICATES_FILENAME
    )
    if not path.exists():
        return ModelFormReplicatesLoad(status="absent")
    try:
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            f"{path} must contain a JSON object, got "
            f"{type(document).__name__}"
        )
    if document.get("artifact") != "model_form_bootstrap_replicates":
        raise ValueError(
            f"{path}: 'artifact' must be "
            f"'model_form_bootstrap_replicates', got "
            f"{document.get('artifact')!r}"
        )
    schema = document.get("schema")
    if isinstance(schema, bool) or schema != 1:
        raise ValueError(
            f"{path}: 'schema' must be 1, got {schema!r}"
        )
    required = (
        "model_form",
        "config",
        "base_fingerprint",
        "base_trained_at",
        "n_train",
        "n_train_matches",
        "n_converged",
        "replicates",
    )
    missing = [key for key in required if key not in document]
    if missing:
        raise ValueError(
            f"{path}: missing required key(s) {missing}"
        )
    config = document["config"]
    if not isinstance(config, dict):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            f"{path}: 'config' must be a JSON object"
        )
    for key in (
        "n_bootstrap_map",
        "bootstrap_seed",
        "resample_unit",
        "temperature",
    ):
        if key not in config:
            raise ValueError(
                f"{path}: config is missing required key {key!r}"
            )
    if config["resample_unit"] != "match":
        raise ValueError(
            f"{path}: config.resample_unit must be 'match', got "
            f"{config['resample_unit']!r}"
        )
    if config["temperature"] != "shared_base":
        raise ValueError(
            f"{path}: config.temperature must be 'shared_base', got "
            f"{config['temperature']!r}"
        )
    fingerprint = document["base_fingerprint"]
    fingerprint_keys = (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        MODEL_FORM_FILENAME,
    )
    if not isinstance(fingerprint, dict) or set(fingerprint) != set(
        fingerprint_keys
    ):
        raise ValueError(
            f"{path}: base_fingerprint must carry exactly "
            f"{list(fingerprint_keys)}"
        )
    if not all(
        isinstance(fingerprint[key], str)
        for key in fingerprint_keys
    ):
        raise ValueError(
            f"{path}: base_fingerprint values must be strings"
        )
    if not isinstance(document["model_form"], str):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            f"{path}: 'model_form' must be a string"
        )
    if not isinstance(document["replicates"], list):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            f"{path}: 'replicates' must be a JSON array"
        )
    sidecar = load_model_form_artifact(output_dir, version)
    if sidecar is None:
        raise ValueError(
            f"{path}: model_form.json sidecar is missing for "
            f"{output_dir}/{version}"
        )
    current = model_form_base_fingerprint(path.parent)
    if current != fingerprint:
        return ModelFormReplicatesLoad(status="stale")
    if document["model_form"] != sidecar["model_form"]["name"]:
        raise ValueError(
            f"{path}: model_form {document['model_form']!r} does not "
            f"match the sidecar's "
            f"{sidecar['model_form']['name']!r}"
        )
    expected_features = list(sidecar["feature_names"])
    if len(document["replicates"]) == 0:
        raise ValueError(
            f"{path}: 'replicates' must be non-empty"
        )
    models = []
    for index, entry in enumerate(document["replicates"]):
        if not isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004 — ValueError contract
                f"{path}: replicate {index} must be a JSON object"
            )
        try:
            model = ordinal_logit.from_dict(entry)
        except KeyError as exc:
            raise ValueError(
                f"{path}: replicate {index} is missing required key "
                f"{exc}"
            ) from exc
        if list(model.feature_names) != expected_features:
            raise ValueError(
                f"{path}: replicate {index} feature_names do not match "
                "the model_form.json sidecar"
            )
        models.append(model)
    return ModelFormReplicatesLoad(
        status="ok", replicates=tuple(models)
    )


def model_form_replicate_rows_fn(
    replicate_models: Sequence[ordinal_logit.OrdinalLogitModel],
    temp_model: temperature_scaling.TemperatureScaledModel,
    player_map_stats_df: pd.DataFrame,
    form_artifact: dict,
    *,
    initial_ratings: Mapping[str, float] | None = None,
) -> Callable[..., list[tuple[float, float, float, float]]]:
    """Build the batched per-replicate probability rows callable.

    Validates every replicate's ``feature_names`` against the sidecar's
    stored region spec and feature names (the same rules
    :func:`_model_form_model_fn` applies). The returned callable
    computes the extended region feature vector once per call, checks
    the cross-region mask once when the temperature artifact carries a
    cross temperature, selects the shared temperature once, then per
    replicate standardizes the vector, computes ``eta`` and calls
    :func:`models.temperature_scaling.predict_proba_with_temperature`
    with that replicate's thresholds. Each row equals the per-replicate
    :func:`_model_form_model_fn` output exactly.

    Args:
        replicate_models: The fitted replicate models to score; must be
            non-empty.
        temp_model: The base temperature artifact supplying the shared
            ``temperature`` (and optional ``cross_temperature``).
        player_map_stats_df: The loaded ``player_map_stats`` table the
            extended feature builder needs.
        form_artifact: The validated ``model_form.json`` dict.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c2, keyword-only; default
            ``None``). Validated once at construction with
            ``features.elo._validate_initial_ratings``; ``None`` or
            empty is closed over as ``None`` and bit-identical to
            today. A non-empty mapping is passed to
            :func:`models._shared.build_region_feature_vector` and
            keys absent from the tables are inert.

    Returns:
        A 6-argument callable ``(team1_id, team2_id, map_name, date,
        matches_df, maps_df) -> list[tuple[float, float, float, float]]``
        with one probability 4-tuple per replicate in input order.

    Raises:
        ValueError: If ``replicate_models`` is empty, if the sidecar
            carries a ``map_scope_policy`` (map-scoped model forms do
            not support bootstrap replicates), if the sidecar's feature
            names do not match its region spec, if any replicate's
            feature names differ from the sidecar's, or if an
            ``initial_ratings`` value is invalid (propagated from
            ``features.elo._validate_initial_ratings``).
        TypeError: If ``initial_ratings`` is not a mapping or has a
            non-string key (propagated from
            ``features.elo._validate_initial_ratings``).
        KeyError: If ``form_artifact`` lacks ``region_spec`` or
            ``feature_names``.
    """
    models = tuple(replicate_models)
    if not models:
        raise ValueError(
            "model_form_replicate_rows_fn requires at least one "
            "replicate model"
        )
    if model_form_map_scope_policy(form_artifact) is not None:
        raise ValueError(
            "map-scoped model forms do not support bootstrap replicates"
        )
    overrides = elo._validate_initial_ratings(initial_ratings)
    region = _shared.region_spec_from_dict(form_artifact["region_spec"])
    names = tuple(form_artifact["feature_names"])
    expected = tuple(_shared.region_feature_names(region))
    if names != expected:
        raise ValueError(
            "model_form.json feature_names do not match the region spec "
            f"or the base ordinal model: artifact={names!r}, "
            f"spec={expected!r}"
        )
    for index, model in enumerate(models):
        if tuple(model.feature_names) != names:
            raise ValueError(
                f"replicate model {index} feature_names do not match "
                f"model_form.json: replicate="
                f"{tuple(model.feature_names)!r}, artifact={names!r}"
            )

    def replicate_rows_fn(
        team1_id: str,
        team2_id: str,
        map_name: str,
        date: str,
        matches_df: pd.DataFrame,
        maps_df: pd.DataFrame,
    ) -> list[tuple[float, float, float, float]]:
        """Predict one four-way vector per replicate model.

        Computes the extended region feature vector once, checks the
        cross-region mask once when a cross temperature exists, selects
        the shared temperature once, then loops the replicates.

        Args:
            team1_id: The queried team1's stable id.
            team2_id: The queried team2's stable id.
            map_name: The map to predict for.
            date: The as-of cutoff.
            matches_df: The full materialised ``matches`` table.
            maps_df: The full materialised ``maps`` table.

        Returns:
            A list of per-replicate four-way probability tuples in
            ``OUTCOME_LABELS`` order.

        Raises:
            ValueError: If a feature computation or probability call
                fails (propagated from
                :func:`models._shared.build_region_feature_vector` /
                :func:`models.temperature_scaling
                .predict_proba_with_temperature`).
            KeyError: If a table lacks a required column (propagated).
        """
        x = _shared.build_region_feature_vector(
            team1_id,
            team2_id,
            map_name,
            date,
            matches_df,
            maps_df,
            player_map_stats_df,
            region,
            initial_ratings=overrides or None,
        )
        is_cross = False
        if temp_model.cross_temperature is not None:
            pair_row = pd.DataFrame(
                {"team1_id": [team1_id], "team2_id": [team2_id]}
            )
            is_cross = bool(
                elo.cross_region_pair_mask(pair_row, matches_df)[0]
            )
        selected = temperature_scaling.select_temperature(
            is_cross,
            temp_model.temperature,
            temp_model.cross_temperature,
        )
        rows: list[tuple[float, float, float, float]] = []
        for model in models:
            xs = ordinal_logit.apply_standardizer(
                x.reshape(1, -1),
                model.standardizer_means,
                model.standardizer_stds,
            )[0]
            eta = float(np.dot(xs, model.coefficients))
            rows.append(
                temperature_scaling.predict_proba_with_temperature(
                    eta, model.thresholds, selected
                )
            )
        return rows

    return replicate_rows_fn


def _four_way_baseline_factory(output_dir: Path, version: str) -> harness.ModelFn:
    """Return the M18 four-way baseline as a model function.

    The trivial stateless factory: it ignores both the dataset location
    arguments (the baseline needs no fitted artifact and no extra
    tables) and returns :func:`evaluation.harness.four_way_baseline_model`
    unchanged, which is already a valid model function.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (ignored by this factory).
        version: The dataset version subdirectory name (ignored by this
            factory).

    Returns:
        :func:`evaluation.harness.four_way_baseline_model` itself.

    Raises:
        Nothing.
    """
    return harness.four_way_baseline_model


def _ordinal_logit_factory(output_dir: Path, version: str) -> harness.ModelFn:
    """Load the fitted ordinal-logit artifact and return its model function.

    The stateful factory for M20's ordinal logistic regression: it reads
    ``<output_dir>/<version>/ordinal_logit_model.json`` (produced by
    ``drivers/train_ordinal_logit.py``), parses it via
    :func:`models.ordinal_logit.from_dict`, loads the
    ``player_map_stats`` table for the same version (the seventh table
    the generic model interface does not pass; see
    :func:`models.ordinal_logit.make_model_fn`), and returns the closure
    :func:`models.ordinal_logit.make_model_fn` builds — which must be
    invoked with the same ``matches_df``/``maps_df`` from this same
    ``<output_dir>/<version>``.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g. ``"v1"``).

    Returns:
        A model function (the 6-argument generic shape) that predicts
        with the fitted ordinal-logit model and the loaded
        ``player_map_stats`` table.

    Raises:
        FileNotFoundError: If ``ordinal_logit_model.json`` or
            ``player_map_stats.parquet`` does not exist for this
            version (i.e. ``train_ordinal_logit.py``/``materialize.py``
            have not been run) — propagated as-is from
            ``json.load``/``pandas.read_parquet``.
        ValueError / KeyError: If the artifact dict is malformed or
            shape-inconsistent (propagated from
            :func:`models.ordinal_logit.from_dict`).
    """
    artifact_path = Path(output_dir) / version / "ordinal_logit_model.json"
    with open(artifact_path, encoding="utf-8") as handle:
        artifact = json.load(handle)
    model = ordinal_logit.from_dict(artifact)
    player_map_stats_df = load_player_map_stats_table(output_dir, version)
    return ordinal_logit.make_model_fn(model, player_map_stats_df)


def _multinomial_logit_factory(output_dir: Path, version: str) -> harness.ModelFn:
    """Load the fitted multinomial-logit artifact and return its model function.

    The stateful factory for M21's multinomial logistic regression: it
    reads ``<output_dir>/<version>/multinomial_logit_model.json``
    (produced by ``drivers/train_multinomial_logit.py``), parses it via
    :func:`models.multinomial_logit.from_dict`, loads the
    ``player_map_stats`` table for the same version (the seventh table
    the generic model interface does not pass; see
    :func:`models.multinomial_logit.make_model_fn`), and returns the
    closure :func:`models.multinomial_logit.make_model_fn` builds —
    which must be invoked with the same ``matches_df``/``maps_df`` from
    this same ``<output_dir>/<version>``. Mirrors
    :func:`_ordinal_logit_factory` exactly.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g. ``"v1"``).

    Returns:
        A model function (the 6-argument generic shape) that predicts
        with the fitted multinomial-logit model and the loaded
        ``player_map_stats`` table.

    Raises:
        FileNotFoundError: If ``multinomial_logit_model.json`` or
            ``player_map_stats.parquet`` does not exist for this
            version (i.e. ``train_multinomial_logit.py``/
            ``materialize.py`` have not been run) — propagated as-is
            from ``json.load``/``pandas.read_parquet``.
        ValueError / KeyError: If the artifact dict is malformed or
            shape-inconsistent (propagated from
            :func:`models.multinomial_logit.from_dict`).
    """
    artifact_path = Path(output_dir) / version / "multinomial_logit_model.json"
    with open(artifact_path, encoding="utf-8") as handle:
        artifact = json.load(handle)
    model = multinomial_logit.from_dict(artifact)
    player_map_stats_df = load_player_map_stats_table(output_dir, version)
    return multinomial_logit.make_model_fn(model, player_map_stats_df)


def _validate_model_form_map_scope(raw) -> map_win_rate.MapScopePolicy:
    """Validate the ``map_scope_policy`` artifact value.

    The stored value must be a dict with exactly the keys ``scope`` and
    ``discount``; the pair is validated by constructing a
    :class:`features.map_win_rate.MapScopePolicy` (which enforces a
    known scope and a finite non-bool discount in ``[0, 1]``).

    Args:
        raw: The raw JSON value stored under
            ``MODEL_FORM_MAP_SCOPE_KEY``.

    Returns:
        The validated :class:`features.map_win_rate.MapScopePolicy`.

    Raises:
        ValueError: If ``raw`` is not a dict with exactly the two keys
            ``scope`` and ``discount``, or if ``MapScopePolicy`` rejects
            the pair.
    """
    if not isinstance(raw, dict):
        raise ValueError(  # noqa: TRY004 - ValueError contract
            "map_scope_policy must be a JSON object with keys "
            f"'scope' and 'discount', got {type(raw).__name__}"
        )
    if set(raw.keys()) != {"scope", "discount"}:
        raise ValueError(
            "map_scope_policy must carry exactly the keys 'scope' and "
            f"'discount', got {sorted(raw.keys())}"
        )
    return map_win_rate.MapScopePolicy(raw["scope"], raw["discount"])


def model_form_map_scope_policy(
    form_artifact: dict,
) -> map_win_rate.MapScopePolicy | None:
    """Return the MapScopePolicy stored in a model_form.json artifact.

    Args:
        form_artifact: The validated ``model_form.json`` dict (from
            :func:`load_model_form_artifact`).

    Returns:
        The validated
        :class:`features.map_win_rate.MapScopePolicy` when the optional
        ``map_scope_policy`` key is present, else ``None``.

    Raises:
        ValueError: If ``form_artifact`` is not a dict, or if the
            ``map_scope_policy`` value fails validation (not a dict with
            exactly ``scope``/``discount``, or an invalid policy).
    """
    if not isinstance(form_artifact, dict):
        raise ValueError(  # noqa: TRY004 - ValueError contract
            "model_form artifact must be a dict, got "
            f"{type(form_artifact).__name__}"
        )
    if MODEL_FORM_MAP_SCOPE_KEY not in form_artifact:
        return None
    return _validate_model_form_map_scope(
        form_artifact[MODEL_FORM_MAP_SCOPE_KEY]
    )


def load_model_form_artifact(
    output_dir: Path, version: str
) -> dict | None:
    """Load and validate the optional ``model_form.json`` sidecar (P35b).

    The sidecar, written only by ``drivers/train_model_form.py``,
    records the model form and its extended feature set. When the file
    does not exist this returns ``None`` (the historical 13-feature
    serving path, e.g. every v1 artifact). When it exists, the parsed
    JSON is validated: it must be a dict with ``artifact ==
    "model_form"``, ``schema == 1`` (a non-bool int), ``feature_names``
    a list of strings, ``region_spec`` a dict and ``model_form`` a dict
    carrying a string ``name``. The optional ``map_scope_policy`` key,
    when present, must be a JSON object with exactly ``scope`` and
    ``discount`` forming a valid
    :class:`features.map_win_rate.MapScopePolicy`.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g. ``"v1"``).

    Returns:
        ``None`` when ``<output_dir>/<version>/model_form.json`` does
        not exist, else the validated artifact dict.

    Raises:
        OSError: On a file-access failure other than the missing file
            (propagated from the file read).
        ValueError: If the file exists but is not valid JSON, or fails
            any of the schema-1 validation checks above (including a
            malformed or invalid ``map_scope_policy``).
    """
    path = Path(output_dir) / version / MODEL_FORM_FILENAME
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        artifact = json.load(handle)
    if not isinstance(artifact, dict):
        raise ValueError(  # noqa: TRY004 — D2: ValueError contract
            f"{path} must contain a JSON object, got "
            f"{type(artifact).__name__}"
        )
    if artifact.get("artifact") != "model_form":
        raise ValueError(
            f"{path}: 'artifact' must be 'model_form', got "
            f"{artifact.get('artifact')!r}"
        )
    schema = artifact.get("schema")
    if isinstance(schema, bool) or schema != 1:
        raise ValueError(
            f"{path}: 'schema' must be 1, got {schema!r}"
        )
    feature_names = artifact.get("feature_names")
    if not isinstance(feature_names, list) or not all(
        isinstance(name, str) for name in feature_names
    ):
        raise ValueError(
            f"{path}: 'feature_names' must be a list of strings"
        )
    if not isinstance(artifact.get("region_spec"), dict):
        raise ValueError(  # noqa: TRY004 — D2: ValueError contract
            f"{path}: 'region_spec' must be a JSON object"
        )
    model_form = artifact.get("model_form")
    if not isinstance(model_form, dict) or not isinstance(
        model_form.get("name"), str
    ):
        raise ValueError(  # noqa: TRY004 — D2: ValueError contract
            f"{path}: 'model_form' must be a JSON object with a string "
            "'name'"
        )
    if MODEL_FORM_MAP_SCOPE_KEY in artifact:
        try:
            _validate_model_form_map_scope(
                artifact[MODEL_FORM_MAP_SCOPE_KEY]
            )
        except ValueError as exc:
            raise ValueError(
                f"{path}: invalid '{MODEL_FORM_MAP_SCOPE_KEY}': {exc}"
            ) from exc
    return artifact


def model_form_model_fn_from_dir(
    model_dir: Path | str,
    player_map_stats_df: pd.DataFrame,
    *,
    initial_ratings: Mapping[str, float] | None = None,
) -> harness.ModelFn | None:
    """Load a flat model directory and return its model-form model fn.

    P37 promotion-gate helper. It reads the base ordinal artifact
    (``ordinal_logit_model.json``), the temperature artifact
    (``temperature_scaling_model.json``) and the optional
    ``model_form.json`` sidecar from a flat model directory. When the
    sidecar is absent it returns ``None`` (the caller uses the raw
    ordinal path instead). When present, it enforces the decision-E
    staleness guard (the temperature artifact's stored thresholds must
    ``np.allclose``-match the base model's thresholds) and returns the
    closure built by :func:`_model_form_model_fn`, which serves the
    extended region feature vector.

    Args:
        model_dir: The flat directory holding the model JSON files
            (e.g. ``data/world``).
        player_map_stats_df: The loaded ``player_map_stats`` table the
            extended feature builder needs.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c2, keyword-only; default
            ``None``). Validated once here with
            ``features.elo._validate_initial_ratings`` and forwarded
            to :func:`_model_form_model_fn` (the closure holds
            ``None`` for empty or absent, else the validated dict).
            ``None`` or empty is bit-identical to today; keys absent
            from the tables are inert.

    Returns:
        A 6-argument model function for a directory carrying
        ``model_form.json``, or ``None`` when the sidecar is absent.

    Raises:
        FileNotFoundError: If the sidecar exists but
            ``ordinal_logit_model.json`` or
            ``temperature_scaling_model.json`` is missing.
        ValueError: If the calibration artifact's thresholds do not
            match the base model's thresholds (decision-E staleness
            guard), if either artifact dict is malformed (propagated
            from ``from_dict``), if ``model_form.json`` fails validation
            (propagated from :func:`load_model_form_artifact`), if its
            feature names do not match the region spec or base model
            (propagated from :func:`_model_form_model_fn`), or if an
            ``initial_ratings`` value is invalid (propagated from
            ``features.elo._validate_initial_ratings``).
        TypeError: If ``initial_ratings`` is not a mapping or has a
            non-string key (propagated from
            ``features.elo._validate_initial_ratings``).
        KeyError: If either artifact dict lacks a required key
            (propagated from the ``from_dict`` functions).
    """
    model_dir = Path(model_dir)
    overrides = elo._validate_initial_ratings(initial_ratings)
    form_artifact = load_model_form_artifact(
        model_dir.parent, model_dir.name
    )
    if form_artifact is None:
        return None
    base_artifact_path = model_dir / "ordinal_logit_model.json"
    with open(base_artifact_path, encoding="utf-8") as handle:
        base_model = ordinal_logit.from_dict(json.load(handle))
    temp_artifact_path = model_dir / "temperature_scaling_model.json"
    with open(temp_artifact_path, encoding="utf-8") as handle:
        temp_model = temperature_scaling.from_dict(json.load(handle))
    if not np.allclose(temp_model.thresholds, base_model.thresholds):
        raise ValueError(
            "temperature_scaling_model.json was calibrated against a "
            "different ordinal_logit_model.json; re-run "
            "train_temperature_scaling.py"
        )
    return _model_form_model_fn(
        base_model,
        temp_model,
        player_map_stats_df,
        form_artifact,
        initial_ratings=overrides or None,
    )


def harness_map_model_fn(
    output_dir: Path,
    version: str,
    ordinal_model: ordinal_logit.OrdinalLogitModel,
    player_map_stats_df: pd.DataFrame,
) -> tuple[harness.ModelFn, str | None]:
    """Resolve the map-model function an evaluation harness should score.

    Shared resolver for the six evaluation harness drivers. It checks
    for the optional ``model_form.json`` sidecar via
    :func:`load_model_form_artifact`. When the sidecar is absent it
    returns the historical raw 13-feature closure built by
    :func:`models.ordinal_logit.make_model_fn` (looked up as a module
    attribute at call time so tests can monkeypatch it) together with
    ``None``. When the sidecar is present it returns the temperature-
    scaled extended-feature serving closure built by
    :func:`model_form_model_fn_from_dir` for ``<output_dir>/<version>``
    together with the sidecar's ``model_form`` name. On the model-form
    path ``ordinal_model`` is unused because the serving closure
    reloads ``ordinal_logit_model.json`` and
    ``temperature_scaling_model.json`` from disk.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g. ``"v1"``
            or ``"world"``).
        ordinal_model: The already-loaded fitted ordinal-logit model,
            used only on the no-sidecar raw path.
        player_map_stats_df: The loaded ``player_map_stats`` table the
            model closure needs.

    Returns:
        A ``(model_fn, form_name)`` pair. On the historical path,
        ``model_fn`` is the raw ordinal-logit closure and ``form_name``
        is ``None``. On the model-form path, ``model_fn`` is the
        temperature-scaled extended-feature closure and ``form_name``
        is the sidecar's string ``model_form.name``.

    Raises:
        OSError: If ``model_form.json`` exists but cannot be read
            (propagated from :func:`load_model_form_artifact`).
        ValueError: If ``model_form.json`` fails schema validation
            (propagated from :func:`load_model_form_artifact`), if the
            temperature thresholds are stale or an artifact is
            malformed or the form's feature names disagree with the
            region spec/base model (propagated from
            :func:`model_form_model_fn_from_dir`), or if
            :func:`models.ordinal_logit.make_model_fn` rejects the
            loaded model (on the raw path).
        KeyError: If a model or form artifact lacks a required key
            (propagated from the ``from_dict`` functions or the
            sidecar lookup).
        FileNotFoundError: If the sidecar exists but a required model
            JSON file is missing (propagated from
            :func:`model_form_model_fn_from_dir`).
    """
    form_artifact = load_model_form_artifact(output_dir, version)
    if form_artifact is None:
        return (
            ordinal_logit.make_model_fn(
                ordinal_model, player_map_stats_df
            ),
            None,
        )
    model_path = Path(output_dir) / version
    model_fn = model_form_model_fn_from_dir(
        model_path, player_map_stats_df
    )
    return model_fn, form_artifact["model_form"]["name"]


def _model_form_model_fn(
    base_model: ordinal_logit.OrdinalLogitModel,
    temp_model: temperature_scaling.TemperatureScaledModel,
    player_map_stats_df: pd.DataFrame,
    form_artifact: dict,
    *,
    initial_ratings: Mapping[str, float] | None = None,
) -> harness.ModelFn:
    """Build the model function for an artifact carrying ``model_form.json``.

    The P35b serving branch of
    :func:`_ordinal_logit_temperature_factory`. Rebuilds the
    :class:`models._shared.RegionFeatureSpec` from the artifact's own
    stored ``region_spec`` (so an artifact keeps serving as it was
    trained even if a preset changes later), resolves the optional
    ``map_scope_policy`` via :func:`model_form_map_scope_policy`,
    verifies that the stored feature names match both the spec and the
    base model, and returns a closure that computes the extended vector
    (passing ``map_scope_policy=`` to
    :func:`models._shared.build_region_feature_vector` only when the
    policy is set) with
    :func:`models._shared.build_region_feature_vector`, standardizes it
    with the base model's means/stds, computes ``eta = dot(xs,
    coefficients)`` and applies the temperature selected by
    :func:`models.temperature_scaling.select_temperature`: the
    cross-region temperature for cross-region pairs when the artifact
    carries one, else the within temperature ``T_w``.

    Args:
        base_model: The loaded base ordinal model (14 or more
            features, matching the artifact).
        temp_model: The loaded temperature artifact (its thresholds
            already staleness-checked against ``base_model``).
        player_map_stats_df: The loaded ``player_map_stats`` table the
            extended feature builder needs.
        form_artifact: The validated ``model_form.json`` dict from
            :func:`load_model_form_artifact`.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c2, keyword-only; default
            ``None``). Validated once at construction with
            ``features.elo._validate_initial_ratings``; the closure
            holds ``None`` for empty or absent, else the validated
            dict, and passes it to
            :func:`models._shared.build_region_feature_vector`.
            ``None`` or empty is bit-identical to today; keys absent
            from the tables are inert.

    Returns:
        A 6-argument model function predicting the four temperature-
        scaled category probabilities in
        :data:`models._shared.OUTCOME_LABELS` order.

    Raises:
        ValueError: If the artifact's stored ``feature_names`` do not
            match ``region_feature_names(region)`` or
            ``base_model.feature_names``, if
            :func:`models._shared.region_spec_from_dict` rejects the
            region spec (propagated), if the optional
            ``map_scope_policy`` fails validation (propagated from
            :func:`model_form_map_scope_policy`), or if an
            ``initial_ratings`` value is invalid (propagated from
            ``features.elo._validate_initial_ratings``).
        TypeError: If ``initial_ratings`` is not a mapping or has a
            non-string key (propagated from
            ``features.elo._validate_initial_ratings``).
        KeyError: If ``form_artifact`` lacks ``region_spec`` or
            ``feature_names``, or if the region spec lacks a required
            key (propagated).
    """
    overrides = elo._validate_initial_ratings(initial_ratings)
    scope_policy = model_form_map_scope_policy(form_artifact)
    region = _shared.region_spec_from_dict(form_artifact["region_spec"])
    names = tuple(form_artifact["feature_names"])
    expected = tuple(_shared.region_feature_names(region))
    if names != expected or names != tuple(base_model.feature_names):
        raise ValueError(
            "model_form.json feature_names do not match the region spec "
            f"or the base ordinal model: artifact={names!r}, "
            f"spec={expected!r}, model={tuple(base_model.feature_names)!r}"
        )

    def model_fn(
        team1_id: str,
        team2_id: str,
        map_name: str,
        date: str,
        matches_df: pd.DataFrame,
        maps_df: pd.DataFrame,
    ) -> tuple[float, float, float, float]:
        """Predict the four temperature-scaled category probabilities.

        Computes the extended region feature vector via
        :func:`models._shared.build_region_feature_vector`, standardizes
        it with the base model's stored training statistics, computes
        ``eta = dot(xs, base_model.coefficients)``, selects the cross or
        within temperature (checking the cross-region mask only when the
        artifact carries a cross temperature) and returns
        :func:`models.temperature_scaling.predict_proba_with_temperature`.

        Args:
            team1_id: The queried team1's stable id ("A").
            team2_id: The queried team2's stable id ("B").
            map_name: The map to predict for.
            date: The as-of cutoff (the map's own match date).
            matches_df: The full materialised ``matches`` table.
            maps_df: The full materialised ``maps`` table.

        Returns:
            The 4-tuple of probabilities in
            :data:`models._shared.OUTCOME_LABELS` order, summing to
            approximately 1 (each clipped into ``[eps, 1-eps]``).

        Raises:
            ValueError: If the feature vector length mismatches the
                base model, the temperature is not positive, or any
                feature computation fails (propagated from
                :func:`models._shared.build_region_feature_vector` /
                :func:`models.ordinal_logit.apply_standardizer` /
                :func:`models.temperature_scaling`
                ``.predict_proba_with_temperature``).
            KeyError: If any table lacks a required column (propagated
                from :func:`models._shared.build_region_feature_vector`
                / ``features.elo.cross_region_pair_mask``).
        """
        if scope_policy is None:
            x = _shared.build_region_feature_vector(
                team1_id,
                team2_id,
                map_name,
                date,
                matches_df,
                maps_df,
                player_map_stats_df,
                region,
                initial_ratings=overrides or None,
            )
        else:
            x = _shared.build_region_feature_vector(
                team1_id,
                team2_id,
                map_name,
                date,
                matches_df,
                maps_df,
                player_map_stats_df,
                region,
                initial_ratings=overrides or None,
                map_scope_policy=scope_policy,
            )
        xs = ordinal_logit.apply_standardizer(
            x.reshape(1, -1),
            base_model.standardizer_means,
            base_model.standardizer_stds,
        )[0]
        eta = float(np.dot(xs, base_model.coefficients))
        is_cross = False
        if temp_model.cross_temperature is not None:
            pair_row = pd.DataFrame(
                {
                    "team1_id": [team1_id],
                    "team2_id": [team2_id],
                }
            )
            is_cross = bool(
                elo.cross_region_pair_mask(pair_row, matches_df)[0]
            )
        selected = temperature_scaling.select_temperature(
            is_cross,
            temp_model.temperature,
            temp_model.cross_temperature,
        )
        return temperature_scaling.predict_proba_with_temperature(
            eta, base_model.thresholds, selected
        )

    return model_fn


def _ordinal_logit_temperature_factory(output_dir: Path, version: str) -> harness.ModelFn:
    """Load the calibrated (temperature-scaled) M20 artifact pair and wrap them.

    The stateful factory for M24's temperature-scaled ordinal logit: it
    loads the base M20 artifact
    (``<output_dir>/<version>/ordinal_logit_model.json``, exactly like
    :func:`_ordinal_logit_factory`) and the calibration artifact
    (``<output_dir>/<version>/temperature_scaling_model.json``, produced
    by ``drivers/train_temperature_scaling.py``), enforces the
    decision-E staleness guard, loads the ``player_map_stats`` table,
    and returns a closure that computes the raw 13-feature vector
    (:func:`models._shared.build_feature_vector`), standardizes it with
    the *base* model's stored training means/stds
    (:func:`models.ordinal_logit.apply_standardizer`), computes
    ``eta = dot(xs, base_model.coefficients)``, and returns
    :func:`models.temperature_scaling.predict_proba_with_temperature`
    applied to ``(eta, base_model.thresholds, temp_model.temperature)``
    — i.e. the fixed final model's own ``(eta, thresholds)`` with the
    single fitted ``T`` (decision E: ``eta``/``thresholds`` always come
    from the one fixed, fully-trained M20 artifact, never from any fold
    model).

    **P35b model-form branch.** When ``<output_dir>/<version>/
    model_form.json`` exists (loaded and validated by
    :func:`load_model_form_artifact`), the factory returns
    :func:`_model_form_model_fn` instead: that closure serves the
    extended region feature set recorded in the sidecar and routes
    cross-region rows to ``temp_model.cross_temperature`` when the
    temperature artifact carries one. When the sidecar is absent (every
    v1 artifact) the historical 13-feature closure below is returned
    unchanged.

    **Staleness guard (decision E, enforced here — do not weaken).**
    The calibration artifact's ``thresholds`` field is a *provenance
    copy* of the base model's thresholds at calibration-fit time. If the
    loaded base model's thresholds do not ``np.allclose``-match that
    stored copy, the factory raises ``ValueError`` rather than silently
    applying a stale ``T`` (e.g. after ``train_ordinal_logit.py`` was
    re-run without re-running ``train_temperature_scaling.py``).

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g. ``"v1"``).

    Returns:
        A model function (the 6-argument generic shape) that predicts
        the four temperature-scaled category probabilities, closing
        over the base model, the calibration model and the loaded
        ``player_map_stats`` table.

    Raises:
        FileNotFoundError: If ``ordinal_logit_model.json``,
            ``temperature_scaling_model.json`` or
            ``player_map_stats.parquet`` does not exist for this
            version (i.e. the two training drivers or
            ``materialize.py`` have not been run) — propagated as-is
            from ``json.load``/``pandas.read_parquet``.
        ValueError: If the calibration artifact's stored thresholds do
            not match the loaded base model's thresholds (the staleness
            guard), if either artifact dict is malformed/
            shape-inconsistent (propagated from the two ``from_dict``
            functions), if ``model_form.json`` exists but fails
            validation (propagated from
            :func:`load_model_form_artifact`), or if the model-form
            feature names do not match the region spec or the base
            model (propagated from :func:`_model_form_model_fn`).
        KeyError: If either artifact dict lacks a required key
            (propagated from the two ``from_dict`` functions).
    """
    base_artifact_path = Path(output_dir) / version / "ordinal_logit_model.json"
    with open(base_artifact_path, encoding="utf-8") as handle:
        base_model = ordinal_logit.from_dict(json.load(handle))
    temp_artifact_path = (
        Path(output_dir) / version / "temperature_scaling_model.json"
    )
    with open(temp_artifact_path, encoding="utf-8") as handle:
        temp_model = temperature_scaling.from_dict(json.load(handle))
    if not np.allclose(temp_model.thresholds, base_model.thresholds):
        raise ValueError(
            "temperature_scaling_model.json was calibrated against a "
            "different ordinal_logit_model.json; re-run "
            "train_temperature_scaling.py"
        )
    player_map_stats_df = load_player_map_stats_table(output_dir, version)
    form_artifact = load_model_form_artifact(output_dir, version)
    if form_artifact is not None:
        return _model_form_model_fn(
            base_model, temp_model, player_map_stats_df, form_artifact
        )

    def model_fn(
        team1_id: str,
        team2_id: str,
        map_name: str,
        date: str,
        matches_df: pd.DataFrame,
        maps_df: pd.DataFrame,
    ) -> tuple[float, float, float, float]:
        """Predict the four temperature-scaled category probabilities.

        Computes the raw 13-feature vector via
        :func:`models._shared.build_feature_vector` (using the
        closed-over ``player_map_stats_df`` — the table the generic
        interface does not pass), standardizes it with the base model's
        stored training-population statistics, computes
        ``eta = dot(xs, base_model.coefficients)``, and returns
        :func:`models.temperature_scaling.predict_proba_with_temperature`
        applied to ``(eta, base_model.thresholds,
        temp_model.temperature)``. See
        :func:`_ordinal_logit_temperature_factory`'s docstring for the
        decision-E contract (fixed final model's ``(eta, thresholds)``,
        single fitted ``T``).

        Args:
            team1_id: The queried team1's stable id ("A").
            team2_id: The queried team2's stable id ("B").
            map_name: The map to predict for.
            date: The as-of cutoff (the map's own match date).
            matches_df: The full materialised ``matches`` table from the
                same dataset version the closed-over
                ``player_map_stats_df`` was loaded from.
            maps_df: The full materialised ``maps`` table from the same
                version.

        Returns:
            The 4-tuple of probabilities in
            :data:`models._shared.OUTCOME_LABELS` order, summing to
            approximately 1 (each clipped into ``[eps, 1-eps]``).

        Raises:
            ValueError: If the feature vector length mismatches the
                base model, if ``temp_model.temperature`` is not
                positive, or if any feature computation fails
                (propagated from :func:`models._shared.build_feature_vector`
                / :func:`models.ordinal_logit.predict_proba`'s shape
                checks / :func:`models.temperature_scaling.predict_proba_with_temperature`).
            KeyError: If any table lacks a required column (propagated
                from :func:`models._shared.build_feature_vector`).
        """
        x = _shared.build_feature_vector(
            team1_id,
            team2_id,
            map_name,
            date,
            matches_df,
            maps_df,
            player_map_stats_df,
        )
        xs = ordinal_logit.apply_standardizer(
            x.reshape(1, -1),
            base_model.standardizer_means,
            base_model.standardizer_stds,
        )[0]
        eta = float(np.dot(xs, base_model.coefficients))
        return temperature_scaling.predict_proba_with_temperature(
            eta, base_model.thresholds, temp_model.temperature
        )

    return model_fn


# The registry of runnable model names -> factories. Each value is a
# :data:`ModelFactory` callable ``(output_dir, version) -> ModelFn``;
# :func:`main` invokes the selected factory with the dataset location
# to obtain the model function, then scores it. ``--model``'s
# ``choices=sorted(MODEL_REGISTRY)`` picks up new keys automatically.
MODEL_REGISTRY: dict[str, ModelFactory] = {
    "four_way_baseline": _four_way_baseline_factory,
    "ordinal_logit": _ordinal_logit_factory,
    "ordinal_logit_temperature": _ordinal_logit_temperature_factory,
    "multinomial_logit": _multinomial_logit_factory,
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the evaluate.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]`` (argparse's standard behavior). Passed
            through explicitly so tests can exercise the flags without
            touching the process-wide ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with three attributes: ``version``
        (``str``, the input/output subdirectory name, default
        ``"v1"``), ``output_dir`` (``str``, the parent directory the
        version subdirectory lives under, default ``"data"``), and
        ``model`` (``str``, the registered model name to evaluate,
        default ``"four_way_baseline"``). Together they locate the
        input tables under ``<output_dir>/<version>/*.parquet``
        (``matches``/``maps``/``labels``/``splits`` always, plus
        ``player_map_stats`` for the fitted ``ordinal_logit``/
        ``multinomial_logit`` models)
        and the two output artifacts
        ``eval_predictions_<model>.parquet`` /
        ``eval_report_<model>.json`` under the same directory. There is
        deliberately no ``--k`` flag: the shrinkage strength is a
        per-model concern a caller tunes by registering their own
        partially-applied model function (see
        :func:`evaluation.harness.four_way_baseline_model`), not a CLI
        concern.

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior,
            e.g. an unknown flag or an unknown ``--model`` value, which
            is rejected by the ``choices=`` constraint rather than
            silently falling back).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Score a registered four-way outcome model against the "
            "held-out test split and write eval_predictions_<model>.parquet "
            "plus eval_report_<model>.json."
        )
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="input/output subdirectory name under --output-dir (default: v1)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "parent directory the version subdirectory lives under "
            "(default: data)"
        ),
    )
    parser.add_argument(
        "--model",
        default="four_way_baseline",
        choices=sorted(MODEL_REGISTRY),
        help=(
            "registered model name to evaluate (default: "
            "four_way_baseline; choices: "
            f"{', '.join(sorted(MODEL_REGISTRY))})"
        ),
    )
    return parser.parse_args(argv)


def load_matches_table(output_dir: Path, version: str) -> pd.DataFrame:
    """Load the materialised matches table for a dataset version.

    Thin wrapper around ``pandas.read_parquet`` isolating the file I/O
    into one function so tests can exercise the pure harness parts
    against in-memory DataFrames and stub/bypass disk entirely.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g.
            ``"v1"``).

    Returns:
        The contents of ``<output_dir>/<version>/matches.parquet`` as a
        ``pandas.DataFrame`` (M8's ``matches`` table).

    Raises:
        FileNotFoundError: If ``matches.parquet`` does not exist for
            this version (i.e. ``materialize.py`` has not been run for
            it) — propagated as-is from ``pandas.read_parquet`` as a
            clear "run materialize.py first" signal rather than
            wrapped.
        OSError: On any other file-access failure (permissions, etc.),
            also propagated as-is.
    """
    return pd.read_parquet(Path(output_dir) / version / "matches.parquet")


def load_feature_matches_table(
    output_dir: Path, version: str
) -> pd.DataFrame:
    """Load and identity-re-key the matches table for feature callers.

    Reads ``matches.parquet`` and ``team_identities.parquet`` and
    returns the D3 re-keyed copy (team ids replaced by identity feature
    keys). Raw page-id keying remains available via
    :func:`load_matches_table`.

    Args:
        output_dir: The parent directory the version subdirectory lives
            under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g. ``"v1"``).

    Returns:
        The re-keyed ``matches`` DataFrame.

    Raises:
        FileNotFoundError: If ``matches.parquet`` is missing, or if
            ``team_identities.parquet`` is missing (see
            :func:`load_identities_table`).
        ValueError / KeyError: Propagated from
            :func:`drivers.identity_keys.rekey_matches` on a stale or
            malformed identity table.
    """
    matches_df = load_matches_table(output_dir, version)
    identities_df = load_identities_table(output_dir, version)
    return identity_keys.rekey_matches(matches_df, identities_df)


def load_identities_table(output_dir: Path, version: str) -> pd.DataFrame:
    """Load the ``team_identities.parquet`` table for a version.

    Args:
        output_dir: The parent directory the version subdirectory lives
            under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g. ``"v1"``).

    Returns:
        The ``team_identities`` DataFrame.

    Raises:
        FileNotFoundError: If ``team_identities.parquet`` is missing —
            the message says to run ``python -m drivers.resolve_identities``
            (or ``scripts/pipeline.sh refresh``).
    """
    identities_path = Path(output_dir) / version / "team_identities.parquet"
    if not identities_path.exists():
        raise FileNotFoundError(
            f"{identities_path} is missing; run "
            "`python -m drivers.resolve_identities` (or "
            "`scripts/pipeline.sh refresh`) to produce it"
        )
    return pd.read_parquet(identities_path)


def load_maps_table(output_dir: Path, version: str) -> pd.DataFrame:
    """Load the materialised maps table for a dataset version.

    Thin wrapper around ``pandas.read_parquet`` isolating the file I/O
    into one function (see :func:`load_matches_table`).

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g.
            ``"v1"``).

    Returns:
        The contents of ``<output_dir>/<version>/maps.parquet`` as a
        ``pandas.DataFrame`` (M8's ``maps`` table).

    Raises:
        FileNotFoundError: If ``maps.parquet`` does not exist for this
            version — propagated as-is from ``pandas.read_parquet``.
        OSError: On any other file-access failure, also propagated
            as-is.
    """
    return pd.read_parquet(Path(output_dir) / version / "maps.parquet")


def load_labels_table(output_dir: Path, version: str) -> pd.DataFrame:
    """Load the materialised labels table for a dataset version.

    Thin wrapper around ``pandas.read_parquet`` isolating the file I/O
    into one function (see :func:`load_matches_table`).

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g.
            ``"v1"``).

    Returns:
        The contents of ``<output_dir>/<version>/labels.parquet`` as a
        ``pandas.DataFrame`` (M9's ``labels`` table).

    Raises:
        FileNotFoundError: If ``labels.parquet`` does not exist for
            this version — propagated as-is from ``pandas.read_parquet``.
        OSError: On any other file-access failure, also propagated
            as-is.
    """
    return pd.read_parquet(Path(output_dir) / version / "labels.parquet")


def load_splits_table(output_dir: Path, version: str) -> pd.DataFrame:
    """Load the materialised splits table for a dataset version.

    Thin wrapper around ``pandas.read_parquet`` isolating the file I/O
    into one function (see :func:`load_matches_table`).

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g.
            ``"v1"``).

    Returns:
        The contents of ``<output_dir>/<version>/splits.parquet`` as a
        ``pandas.DataFrame`` (M10's ``splits`` table).

    Raises:
        FileNotFoundError: If ``splits.parquet`` does not exist for
            this version — propagated as-is from ``pandas.read_parquet``.
        OSError: On any other file-access failure, also propagated
            as-is.
    """
    return pd.read_parquet(Path(output_dir) / version / "splits.parquet")


def load_veto_actions_table(output_dir: Path, version: str) -> pd.DataFrame:
    """Load the materialised veto_actions table for a dataset version.

    Thin wrapper around ``pandas.read_parquet`` isolating the file I/O
    into one function (see :func:`load_matches_table`).

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g.
            ``"v1"``).

    Returns:
        The contents of ``<output_dir>/<version>/veto_actions.parquet``
        as a ``pandas.DataFrame`` (M4's ``veto_actions`` table).

    Raises:
        FileNotFoundError: If ``veto_actions.parquet`` does not exist
            for this version (i.e. ``materialize.py`` has not been run
            for it) — propagated as-is from ``pandas.read_parquet``.
        OSError: On any other file-access failure, also propagated
            as-is.
    """
    return pd.read_parquet(Path(output_dir) / version / "veto_actions.parquet")


def load_player_map_stats_table(output_dir: Path, version: str) -> pd.DataFrame:
    """Load the materialised player_map_stats table for a dataset version.

    Thin wrapper around ``pandas.read_parquet`` isolating the file I/O
    into one function (see :func:`load_matches_table`). This is the
    fifth input table: the fitted ``ordinal_logit``/``multinomial_logit``
    models need it at load time (their feature vectors consume M16/M17
    features that read player rows), while the stateless baseline and
    the harness itself do not — so only the two fitted-model factories
    call this helper.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g.
            ``"v1"``).

    Returns:
        The contents of ``<output_dir>/<version>/player_map_stats.parquet``
        as a ``pandas.DataFrame`` (M8's ``player_map_stats`` table).

    Raises:
        FileNotFoundError: If ``player_map_stats.parquet`` does not
            exist for this version (i.e. ``materialize.py`` has not
            been run for it) — propagated as-is from
            ``pandas.read_parquet``.
        OSError: On any other file-access failure (permissions, etc.),
            also propagated as-is.
    """
    return pd.read_parquet(Path(output_dir) / version / "player_map_stats.parquet")


def write_predictions_table(
    scored_df: pd.DataFrame,
    output_dir: Path,
    version: str,
    model_name: str,
) -> None:
    """Write the per-map scored predictions artifact to disk.

    Writes ``<output_dir>/<version>/eval_predictions_<model_name>.parquet``
    via :func:`table_io.write_parquet` (``index=False``), creating the
    version directory (including parents) if it does not already exist.
    Overwrites any previous file of the same model name in place —
    re-evaluating the same version+model replaces the artifact rather
    than erroring, matching the idempotent re-run story tasks 008/009
    established, while a different model name never clobbers an
    existing model's artifact.

    Args:
        scored_df: The scored table from
            :func:`evaluation.harness.score_held_out_maps` to write.
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g.
            ``"v1"``).
        model_name: The registered model name (the ``--model`` value)
            to scope the artifact filename by.

    Returns:
        None.

    Raises:
        OSError: If the directory cannot be created or the file cannot
            be written (e.g. permissions or disk errors).
        ValueError: If the table contains a value that cannot be
            serialized to Parquet (propagated from
            :func:`table_io.write_parquet` / ``DataFrame.to_parquet``).
    """
    write_parquet(
        scored_df,
        Path(output_dir) / version / f"eval_predictions_{model_name}.parquet",
    )


def write_report(
    report: dict,
    output_dir: Path,
    version: str,
    model_name: str,
) -> None:
    """Write the evaluation report artifact to disk as JSON.

    Writes ``<output_dir>/<version>/eval_report_<model_name>.json`` via
    ``json.dumps(report, indent=2, sort_keys=True)`` (plus a trailing
    newline), creating the version directory (including parents) if it
    does not already exist — the same serialization
    ``materialize.py``'s ``write_materialised_tables`` uses for
    ``report.json``. Overwrites any previous file of the same model
    name in place (see :func:`write_predictions_table`).

    Args:
        report: The JSON-serializable report dict from
            :func:`evaluation.harness.build_evaluation_report`.
        output_dir: The parent directory the version subdirectory
            lives under (e.g. ``Path("data")``).
        version: The dataset version subdirectory name (e.g.
            ``"v1"``).
        model_name: The registered model name (the ``--model`` value)
            to scope the artifact filename by.

    Returns:
        None.

    Raises:
        TypeError: If ``report`` contains a value that is not
            JSON-serializable (propagated from ``json.dumps``; the
            harness guarantees it is not, but a hand-built dict could
            be).
        OSError: If the directory cannot be created or the file cannot
            be written (e.g. permissions or disk errors).
    """
    path = Path(output_dir) / version / f"eval_report_{model_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the model evaluation end to end.

    Logging is configured first so the summary line is visible from the
    CLI. The evaluation tables are loaded for the requested version
    (``matches``/``maps``/``labels``/``splits`` via the ``load_*``
    helpers; ``player_map_stats`` is loaded lazily inside the
    ``ordinal_logit``/``multinomial_logit`` factories), the held-out
    map set is assembled
    (:func:`evaluation.harness.build_held_out_maps`), the registered
    model's factory is invoked with the dataset location to obtain the
    model function, which is scored over the held-out set
    (:func:`evaluation.harness.score_held_out_maps`), the report is
    built (:func:`evaluation.harness.build_evaluation_report`). For
    the ``ordinal_logit_temperature`` model, when the optional
    ``model_form.json`` sidecar is present
    (:func:`load_model_form_artifact` returns it), the report is
    stamped with the top-level provenance key ``map_model_form`` =
    ``<model_form.name>`` so downstream summary/export code can tell
    which model design the numbers describe; with no sidecar the report
    shape is unchanged. Both artifacts are then written (see
    :func:`write_predictions_table` / :func:`write_report`), and a
    one-line summary of the headline numbers is logged (mirroring
    ``materialize.py``/``labels.py``'s summary-line convention).

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` always. There is no nonzero exit-code path: the hard
            failures (empty held-out set, unscorable model output) are
            raises that propagate to the caller, matching
            ``splits.py``/``labels.py``'s raise-for-invariant-break
            doctrine rather than a second success/failure channel.

    Raises:
        FileNotFoundError: If any of the evaluation tables (or the
            ``player_map_stats`` table, for the ``ordinal_logit``/
            ``multinomial_logit`` models) does not exist for the requested version
            (propagated from the ``load_*`` helpers).
        SystemExit: If ``--model`` is not a registered name (rejected
            by argparse ``choices=`` in :func:`parse_args`).
        ValueError: If the held-out set is empty, a model output is
            not a valid 4-vector, or a metric cannot be computed
            (propagated from the harness's pure functions); or if
            ``model_form.json`` exists but fails validation for the
            ``ordinal_logit_temperature`` model (propagated from
            :func:`load_model_form_artifact`).
        OSError / TypeError / ValueError: If an output artifact cannot
            be written (propagated from the ``write_*`` helpers).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    output_dir = Path(args.output_dir)
    matches_df = load_feature_matches_table(output_dir, args.version)
    maps_df = load_maps_table(output_dir, args.version)
    labels_df = load_labels_table(output_dir, args.version)
    splits_df = load_splits_table(output_dir, args.version)

    model_fn = MODEL_REGISTRY[args.model](output_dir, args.version)
    held_out_df = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df
    )
    scored_df = harness.score_held_out_maps(
        model_fn, held_out_df, matches_df, maps_df
    )
    report = harness.build_evaluation_report(scored_df)
    if args.model == "ordinal_logit_temperature":
        form_artifact = load_model_form_artifact(output_dir, args.version)
        if form_artifact is not None:
            report["map_model_form"] = form_artifact["model_form"]["name"]

    write_predictions_table(scored_df, output_dir, args.version, args.model)
    write_report(report, output_dir, args.version, args.model)

    logger.info(
        "evaluated model %r on %d held-out maps (%s/%s): "
        "mean_rps=%.6f mean_log_loss=%.6f marginal_binary_accuracy=%.6f "
        "most_miscalibrated_category=%s",
        args.model,
        report["n_eval"],
        output_dir,
        args.version,
        report["mean_rps"],
        report["mean_log_loss"],
        report["marginal_binary_accuracy"],
        report["most_miscalibrated_category"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
