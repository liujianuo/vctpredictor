"""Command-line training of one adopted model form (P35b, task 117).

Trains a named :data:`models._shared.MODEL_FORM_SPECS` form end to end:
the extended feature matrix is built with
:func:`models._shared.build_region_feature_matrix` over the same train
rows the historical trainer used
(:func:`evaluation.harness.build_held_out_maps` with ``split="train"``
against ``splits.parquet``), and the final unweighted ordinal fit plus
the walk-forward out-of-fold temperature (and optional cross-region
temperature) come from :func:`evaluation.region_splits.fit_window` --
the exact fit procedure M49/M50b evaluated. This replaces the two-step
``train_ordinal_logit`` + ``train_temperature_scaling`` pipeline in
model-form mode only; those two trainers are unchanged.

Artifacts written per run into ``<output_dir>/<version>/`` (all with
``json.dumps(..., indent=2, sort_keys=True) + "\\n"``):

- ``ordinal_logit_model.json`` -- :func:`models.ordinal_logit.to_dict`
  of the final 14-column (or spec-width) model;
- ``temperature_scaling_model.json`` -- the OOF temperature artifact,
  carrying an optional ``cross_temperature`` key only when the form
  fits one;
- ``model_form.json`` -- the deterministic form description (schema 1:
  ``artifact``, ``schema``, ``model_form``, ``region_spec``,
  ``feature_names``). Its presence is what makes
  :func:`drivers.evaluate._ordinal_logit_temperature_factory` serve the
  extended feature set; see :func:`model_form_artifact`.

Exit codes:

- ``0`` -- always on success (a one-line summary is logged). Hard
  failures raise and propagate (mirroring the other trainers'
  raise-for-invariant-break doctrine); an unknown ``--model-form`` name
  raises ``ValueError`` from :func:`resolve_model_form`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from drivers import evaluate
from drivers.evaluate import MODEL_FORM_FILENAME
from evaluation import harness, region_splits
from features import elo
from models import _shared, ordinal_logit, temperature_scaling
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The model_form.json artifact schema version (D2).
MODEL_FORM_ARTIFACT_SCHEMA = 1

# The literal alias that resolves to models._shared.ADOPTED_MODEL_FORM at
# run time.
ADOPTED_ALIAS = "adopted"


def resolve_model_form(name: str) -> str:
    """Resolve a model-form name or the ``adopted`` alias.

    ``"adopted"`` resolves to :data:`models._shared.ADOPTED_MODEL_FORM`
    at call time; any other value must be a key of
    :data:`models._shared.MODEL_FORM_SPECS`.

    Args:
        name: The requested form name or ``"adopted"``.

    Returns:
        The concrete model-form key.

    Raises:
        ValueError: If ``name`` is neither ``"adopted"`` nor a key of
            :data:`models._shared.MODEL_FORM_SPECS` (the message lists
            the valid names).
    """
    if name == ADOPTED_ALIAS:
        return _shared.ADOPTED_MODEL_FORM
    if name in _shared.MODEL_FORM_SPECS:
        return name
    valid = sorted(_shared.MODEL_FORM_SPECS)
    raise ValueError(
        f"unknown model form {name!r}; valid names are {valid} "
        f"plus {ADOPTED_ALIAS!r}"
    )


def model_form_artifact(name: str) -> dict:
    """Build the deterministic ``model_form.json`` dict for one form (D2).

    Resolves ``name`` via :func:`resolve_model_form`, then emits the
    schema-1 sidecar: ``artifact`` (``"model_form"``), ``schema`` (1),
    ``model_form`` (exactly :func:`models._shared.model_form_to_dict`),
    ``region_spec`` (the four region-spec fields) and ``feature_names``
    (the ordered :func:`models._shared.region_feature_names` list). It
    describes the form only (no fitted numbers), so it is deterministic
    per form.

    Args:
        name: The model-form key or ``"adopted"``.

    Returns:
        A plain JSON-serializable dict with keys ``artifact``,
        ``schema``, ``model_form``, ``region_spec`` and
        ``feature_names``.

    Raises:
        ValueError: If ``name`` is not a known form or ``adopted``
            (propagated from :func:`resolve_model_form`).
        KeyError: If the form's ``feature_set`` is not a key of
            :data:`models._shared.M48_FEATURE_SPECS`.
    """
    resolved = resolve_model_form(name)
    form = _shared.MODEL_FORM_SPECS[resolved]
    region = _shared.M48_FEATURE_SPECS[form.feature_set]
    return {
        "artifact": "model_form",
        "schema": MODEL_FORM_ARTIFACT_SCHEMA,
        "model_form": _shared.model_form_to_dict(resolved),
        "region_spec": {
            "fold_prior_sd": float(region.fold_prior_sd),
            "tau_all": float(region.tau_all),
            "tau_season": float(region.tau_season),
            "include_cross_elo": bool(region.include_cross_elo),
        },
        "feature_names": list(_shared.region_feature_names(region)),
    }


def fit_model_form(
    name: str,
    matches_df,
    maps_df,
    labels_df,
    splits_df,
    player_map_stats_df,
) -> region_splits.WindowFit:
    """Fit one model form's final model and OOF temperature.

    Resolves ``name``, builds the extended design matrix over the same
    train rows the historical trainer used, and delegates the final
    unweighted ordinal fit plus the walk-forward OOF temperature (and
    optional cross-region temperature) to
    :func:`evaluation.region_splits.fit_window` -- the exact function
    M49/M50b evaluated.

    Args:
        name: The model-form key or ``"adopted"``.
        matches_df: The materialised (identity-re-keyed) ``matches``
            table.
        maps_df: The materialised ``maps`` table.
        labels_df: The materialised ``labels`` table.
        splits_df: The materialised ``splits`` table (its ``train``
            rows select the training matches and the fold table).
        player_map_stats_df: The materialised ``player_map_stats``
            table.

    Returns:
        The :class:`evaluation.region_splits.WindowFit` holding the
        final model, the fitted temperature, the cross temperature (or
        ``None``), the calibration NLLs, the OOF coverage and the
        temperature grid metadata.

    Raises:
        ValueError: If ``name`` is unknown (propagated from
            :func:`resolve_model_form`), the train split is empty
            (propagated from :func:`evaluation.harness.build_held_out_maps`),
            or a feature/fit computation fails (propagated from
            :func:`models._shared.build_region_feature_matrix` /
            :func:`evaluation.region_splits.fit_window`).
        KeyError: If a table lacks a required column (propagated from
            the harness / feature modules).
    """
    resolved = resolve_model_form(name)
    form = _shared.MODEL_FORM_SPECS[resolved]
    region = _shared.M48_FEATURE_SPECS[form.feature_set]
    names = _shared.region_feature_names(region)
    penalty = _shared.model_form_penalty_vector(form, names)
    rows = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df, split="train"
    )
    X = _shared.build_region_feature_matrix(
        rows, matches_df, maps_df, player_map_stats_df, region
    )
    y = rows["outcome_ordinal"].to_numpy(dtype=int)
    train_ids = set(
        splits_df.loc[splits_df["split"] == "train", "match_id"]
    )
    train_matches_df = (
        matches_df[matches_df["match_id"].isin(train_ids)][
            ["match_id", "date"]
        ]
        .reset_index(drop=True)
    )
    row_is_cross = (
        elo.cross_region_pair_mask(rows, matches_df)
        if form.cross_temperature_prior_sd is not None
        else None
    )
    return region_splits.fit_window(
        X,
        y,
        rows["match_id"].to_numpy(),
        np.ones(len(rows), dtype=bool),
        train_matches_df,
        float(form.l2_lambda),
        feature_names=names,
        penalty_weights=penalty,
        row_is_cross=row_is_cross,
        cross_temperature_prior_sd=form.cross_temperature_prior_sd,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the train_model_form.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (required ``str``),
        ``output_dir`` (``str``, default
        ``utils.table_io.DEFAULT_OUTPUT_DIR``) and ``model_form``
        (``str``, default ``"adopted"``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behavior, e.g. a missing ``--version``).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Train one adopted model form (extended region features + "
            "OOF temperature) and write ordinal_logit_model.json, "
            "temperature_scaling_model.json and model_form.json."
        )
    )
    parser.add_argument(
        "--version",
        required=True,
        help="input/output subdirectory name under --output-dir",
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
        "--model-form",
        default=ADOPTED_ALIAS,
        help=(
            "model form name (key of MODEL_FORM_SPECS) or 'adopted' "
            "for ADOPTED_MODEL_FORM (default: adopted)"
        ),
    )
    return parser.parse_args(argv)


def _write_json(path: Path, obj: dict) -> None:
    """Write one artifact dict with the repo's deterministic JSON format.

    Creates the parent directory when missing and writes
    ``json.dumps(obj, indent=2, sort_keys=True) + "\\n"`` in UTF-8.

    Args:
        path: The destination artifact path.
        obj: The plain JSON-serializable dict to write.

    Returns:
        Nothing.

    Raises:
        OSError: If the parent directory cannot be created or the file
            cannot be written (propagated from pathlib).
        TypeError: If ``obj`` is not JSON-serializable (propagated
            from ``json.dumps``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Train one model form end to end and write its three artifacts.

    Logging is configured first; the five input tables are loaded via
    the :mod:`drivers.evaluate` loaders; the form name is resolved via
    :func:`resolve_model_form`; :func:`fit_model_form` fits the model;
    and ``ordinal_logit_model.json``,
    ``temperature_scaling_model.json`` and ``model_form.json`` are
    written under ``<output_dir>/<version>/``. One summary line is
    logged.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If ``--model-form`` is unknown (propagated from
            :func:`resolve_model_form`, not converted to a parser
            error), or a feature/fit computation fails.
        FileNotFoundError: If any of the five input tables is missing
            (propagated from the ``drivers.evaluate`` loaders).
        KeyError: If any table lacks a required column.
        OSError / TypeError: If an artifact cannot be written.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    matches_df = evaluate.load_feature_matches_table(
        output_dir, args.version
    )
    maps_df = evaluate.load_maps_table(output_dir, args.version)
    labels_df = evaluate.load_labels_table(output_dir, args.version)
    splits_df = evaluate.load_splits_table(output_dir, args.version)
    player_map_stats_df = evaluate.load_player_map_stats_table(
        output_dir, args.version
    )
    name = resolve_model_form(args.model_form)
    fit = fit_model_form(
        name,
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        player_map_stats_df,
    )
    version_dir = output_dir / args.version
    _write_json(
        version_dir / "ordinal_logit_model.json",
        ordinal_logit.to_dict(fit.model),
    )
    temp_model = temperature_scaling.TemperatureScaledModel(
        temperature=fit.temperature,
        thresholds=fit.model.thresholds,
        n_calibration=fit.n_calibration,
        oof_coverage=fit.oof_coverage,
        t_grid_min=fit.t_grid_min,
        t_grid_max=fit.t_grid_max,
        calibration_nll_at_t1=fit.calibration_nll_at_t1,
        calibration_nll_at_t_star=fit.calibration_nll_at_t_star,
        cross_temperature=fit.cross_temperature,
    )
    _write_json(
        version_dir / "temperature_scaling_model.json",
        temperature_scaling.to_dict(temp_model),
    )
    _write_json(
        version_dir / MODEL_FORM_FILENAME,
        model_form_artifact(name),
    )
    logger.info(
        "trained model form %s on %d maps: converged=%s T=%.6f T_c=%s",
        name,
        fit.model.n_train,
        fit.model.converged,
        fit.temperature,
        fit.cross_temperature,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
