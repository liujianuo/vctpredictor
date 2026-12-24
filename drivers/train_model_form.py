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
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from drivers import cold_start_priors, evaluate
from drivers.evaluate import MODEL_FORM_FILENAME
from evaluation import bootstrap_intervals, harness, region_splits
from features import elo, map_win_rate
from models import _shared, ordinal_logit, temperature_scaling
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The model_form.json artifact schema version (D2).
MODEL_FORM_ARTIFACT_SCHEMA = 1


@dataclass(frozen=True)
class ModelFormDesign:
    """The shared model-form train design built once for fitting.

    Attributes:
        form_name: The resolved concrete model-form key.
        rows: The held-out train row table the design was built over.
        X: The ``(n, p)`` extended region feature matrix.
        y: The ``(n,)`` integer outcome-ordinal label vector.
        feature_names: The ordered feature-name tuple.
        penalty_weights: The per-feature L2 penalty vector, or ``None``.
        l2_lambda: The L2 regularization strength.
        train_matches_df: The ``match_id``/``date`` train match table.
        row_is_cross: The cross-region boolean mask, or ``None`` when the
            form has no cross temperature.
        cross_temperature_prior_sd: The form's cross temperature prior
            SD, or ``None``.

    Returns:
        Nothing (a frozen dataclass instance constructed by
        :func:`build_model_form_design`).

    Raises:
        Nothing (a frozen dataclass with no validation).
    """

    form_name: str
    rows: object
    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    penalty_weights: np.ndarray | None
    l2_lambda: float
    train_matches_df: object
    row_is_cross: np.ndarray | None
    cross_temperature_prior_sd: float | None


def build_model_form_design(
    name: str,
    matches_df,
    maps_df,
    labels_df,
    splits_df,
    player_map_stats_df,
    *,
    initial_ratings=None,
    map_scope_policy: map_win_rate.MapScopePolicy | None = None,
) -> ModelFormDesign:
    """Build the shared extended design matrix for one model form.

    Resolves ``name``, collects the same train rows
    :func:`fit_model_form` uses, builds the extended region feature
    matrix once with
    :func:`models._shared.build_region_feature_matrix`, and returns a
    :class:`ModelFormDesign` holding the rows, matrix, labels, feature
    names, penalty weights, fold table and optional cross mask.

    Args:
        name: The model-form key or ``"adopted"``.
        matches_df: The materialised (identity-re-keyed) ``matches``
            table.
        maps_df: The materialised ``maps`` table.
        labels_df: The materialised ``labels`` table.
        splits_df: The materialised ``splits`` table.
        player_map_stats_df: The materialised ``player_map_stats``
            table.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c2, keyword-only; default
            ``None``), forwarded to
            :func:`models._shared.build_region_feature_matrix`.
            ``None`` or empty is bit-identical to today.
        map_scope_policy: Optional
            :class:`features.map_win_rate.MapScopePolicy` (keyword-only;
            default ``None``). Forwarded to
            :func:`models._shared.build_region_feature_matrix` only when
            not ``None``; ``None`` runs the unmodified path and leaves
            output byte-identical.

    Returns:
        The :class:`ModelFormDesign` for the resolved form.

    Raises:
        ValueError: If ``name`` is unknown (propagated from
            :func:`resolve_model_form`), the train split is empty
            (propagated from :func:`evaluation.harness
            .build_held_out_maps`), a feature computation fails, if
            ``map_scope_policy`` is neither ``None`` nor a
            :class:`features.map_win_rate.MapScopePolicy`, or if a
            non-empty ``initial_ratings`` mapping is combined with a
            non-zero fold prior SD (propagated from
            :func:`models._shared.build_region_feature_matrix`).
        KeyError: If a table lacks a required column.
        TypeError: If ``initial_ratings`` is not a mapping or has a
            non-string key (propagated from
            :func:`models._shared.build_region_feature_matrix`).
    """
    resolved = resolve_model_form(name)
    scope_policy = map_win_rate._validate_map_scope_policy(
        map_scope_policy
    )
    form = _shared.MODEL_FORM_SPECS[resolved]
    region = _shared.M48_FEATURE_SPECS[form.feature_set]
    names = _shared.region_feature_names(region)
    penalty = _shared.model_form_penalty_vector(form, names)
    rows = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df, split="train"
    )
    scope_kwargs: dict[str, object] = {}
    if scope_policy is not None:
        scope_kwargs["map_scope_policy"] = scope_policy
    if initial_ratings:
        X = _shared.build_region_feature_matrix(
            rows, matches_df, maps_df, player_map_stats_df, region,
            initial_ratings=initial_ratings,
            **scope_kwargs,
        )
    else:
        X = _shared.build_region_feature_matrix(
            rows, matches_df, maps_df, player_map_stats_df, region,
            **scope_kwargs,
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
    return ModelFormDesign(
        form_name=resolved,
        rows=rows,
        X=X,
        y=y,
        feature_names=names,
        penalty_weights=penalty,
        l2_lambda=float(form.l2_lambda),
        train_matches_df=train_matches_df,
        row_is_cross=row_is_cross,
        cross_temperature_prior_sd=form.cross_temperature_prior_sd,
    )


def fit_model_form_replicates(
    design: ModelFormDesign,
    n_replicates: int,
    rng: np.random.Generator,
) -> list[ordinal_logit.OrdinalLogitModel]:
    """Fit ``n_replicates`` match-block-bootstrap model-form refits.

    Each replicate draws match-level block row indices via
    :func:`evaluation.bootstrap_intervals.block_bootstrap_row_indices`
    from the design's train row match ids, consuming ``rng``
    sequentially, then indexes the prebuilt ``design.X``/``design.y``
    and refits with the form's ``l2_lambda``, feature names and
    penalty weights. Non-converged fits are kept.

    Args:
        design: The shared :class:`ModelFormDesign` to resample.
        n_replicates: The number of replicate models to fit; must be
            positive.
        rng: The ``numpy.random.Generator`` consumed sequentially, one
            draw per replicate.

    Returns:
        A list of ``n_replicates`` fitted
            :class:`models.ordinal_logit.OrdinalLogitModel` objects.

    Raises:
        ValueError: If ``n_replicates`` is not positive, if a
            replicate has non-finite coefficients or thresholds, or if
            ``models.ordinal_logit.fit`` rejects the resampled inputs.
    """
    if n_replicates < 1:
        raise ValueError(
            f"n_replicates must be a positive integer, got {n_replicates}"
        )
    row_match_ids = design.rows["match_id"].to_numpy()
    models: list[ordinal_logit.OrdinalLogitModel] = []
    for replicate_index in range(n_replicates):
        idx = bootstrap_intervals.block_bootstrap_row_indices(
            row_match_ids, rng
        )
        model = ordinal_logit.fit(
            design.X[idx],
            design.y[idx],
            l2_lambda=design.l2_lambda,
            feature_names=design.feature_names,
            penalty_weights=design.penalty_weights,
        )
        if not (
            np.all(np.isfinite(model.coefficients))
            and np.all(np.isfinite(model.thresholds))
        ):
            raise ValueError(
                f"replicate {replicate_index} produced non-finite "
                "coefficients or thresholds"
            )
        models.append(model)
    return models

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


def model_form_artifact(
    name: str,
    *,
    map_scope_policy: map_win_rate.MapScopePolicy | None = None,
) -> dict:
    """Build the deterministic ``model_form.json`` dict for one form (D2).

    Resolves ``name`` via :func:`resolve_model_form`, then emits the
    schema-1 sidecar: ``artifact`` (``"model_form"``), ``schema`` (1),
    ``model_form`` (exactly :func:`models._shared.model_form_to_dict`),
    ``region_spec`` (the four region-spec fields) and ``feature_names``
    (the ordered :func:`models._shared.region_feature_names` list). It
    describes the form only (no fitted numbers), so it is deterministic
    per form, plus the optional ``map_scope_policy`` key (with exactly
    ``scope`` and ``discount``) only when a policy is supplied.

    Args:
        name: The model-form key or ``"adopted"``.
        map_scope_policy: Optional
            :class:`features.map_win_rate.MapScopePolicy` (keyword-only;
            default ``None``). When set, ``map_scope_policy`` is added
            to the sidecar; ``None`` leaves the dict byte-identical to
            today.

    Returns:
        A plain JSON-serializable dict with keys ``artifact``,
        ``schema``, ``model_form``, ``region_spec`` and
        ``feature_names``, plus ``map_scope_policy`` when a policy is
        supplied.

    Raises:
        ValueError: If ``name`` is not a known form or ``adopted``
            (propagated from :func:`resolve_model_form`), or if
            ``map_scope_policy`` is neither ``None`` nor a
            :class:`features.map_win_rate.MapScopePolicy`.
        KeyError: If the form's ``feature_set`` is not a key of
            :data:`models._shared.M48_FEATURE_SPECS`.
    """
    resolved = resolve_model_form(name)
    scope_policy = map_win_rate._validate_map_scope_policy(
        map_scope_policy
    )
    form = _shared.MODEL_FORM_SPECS[resolved]
    region = _shared.M48_FEATURE_SPECS[form.feature_set]
    artifact = {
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
    if scope_policy is not None:
        artifact[evaluate.MODEL_FORM_MAP_SCOPE_KEY] = {
            "scope": scope_policy.scope,
            "discount": float(scope_policy.discount),
        }
    return artifact


def fit_model_form(
    name: str,
    matches_df,
    maps_df,
    labels_df,
    splits_df,
    player_map_stats_df,
    *,
    initial_ratings=None,
    map_scope_policy: map_win_rate.MapScopePolicy | None = None,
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
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c2, keyword-only; default
            ``None``), forwarded to :func:`build_model_form_design`.
            ``None`` or empty is bit-identical to today.
        map_scope_policy: Optional
            :class:`features.map_win_rate.MapScopePolicy` (keyword-only;
            default ``None``), forwarded to
            :func:`build_model_form_design`. ``None`` leaves output
            byte-identical.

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
    design = build_model_form_design(
        name,
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        player_map_stats_df,
        initial_ratings=initial_ratings,
        map_scope_policy=map_scope_policy,
    )
    return region_splits.fit_window(
        design.X,
        design.y,
        design.rows["match_id"].to_numpy(),
        np.ones(len(design.rows), dtype=bool),
        design.train_matches_df,
        design.l2_lambda,
        feature_names=design.feature_names,
        penalty_weights=design.penalty_weights,
        row_is_cross=design.row_is_cross,
        cross_temperature_prior_sd=design.cross_temperature_prior_sd,
    )


def _parse_map_scope(value: str) -> map_win_rate.MapScopePolicy:
    """Parse a ``SCOPE:LAMBDA`` CLI value into a MapScopePolicy.

    Args:
        value: The raw ``--map-scope`` value, e.g. ``"era:0"`` or
            ``"stint:0.5"``.

    Returns:
        The validated :class:`features.map_win_rate.MapScopePolicy`.

    Raises:
        argparse.ArgumentTypeError: If the value is not exactly
            ``SCOPE:LAMBDA`` with a parseable float lambda accepted by
            :class:`features.map_win_rate.MapScopePolicy`.
    """
    parts = value.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"--map-scope must be SCOPE:LAMBDA, got {value!r}"
        )
    scope, raw_lambda = parts
    try:
        discount = float(raw_lambda)
        return map_win_rate.MapScopePolicy(scope, discount)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --map-scope {value!r}: {exc}"
        ) from exc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the train_model_form.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (required ``str``),
        ``output_dir`` (``str``, default
        ``utils.table_io.DEFAULT_OUTPUT_DIR``), ``model_form``
        (``str``, default ``"adopted"``), ``tier2_dir`` (``str | None``,
        default ``None`` meaning ``<output_dir>/tier2``),
        ``no_cold_start_prior`` (``bool`` flag), ``map_scope``
        (:class:`features.map_win_rate.MapScopePolicy | None`, default
        ``None``) and ``artifact_dir`` (``str | None``, default
        ``None`` meaning ``<output_dir>/<version>``).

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
    parser.add_argument(
        "--tier2-dir",
        default=None,
        help=(
            "directory holding the compact tier-2 artifact "
            "(default: <output-dir>/tier2)"
        ),
    )
    parser.add_argument(
        "--no-cold-start-prior",
        action="store_true",
        help=(
            "train flat (skip the M55c2 in-corpus cold-start priors)"
        ),
    )
    parser.add_argument(
        "--map-scope",
        type=_parse_map_scope,
        default=None,
        help=(
            "optional map-scope policy as SCOPE:LAMBDA (e.g. era:0), "
            "written to model_form.json and used in the design matrix"
        ),
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help=(
            "directory the three artifacts are written to (default: "
            "<output-dir>/<version>)"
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
    written under ``<output_dir>/<version>/`` (or ``--artifact-dir``
    when given). One summary line is logged.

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
    tier2_dir = (
        Path(args.tier2_dir)
        if args.tier2_dir is not None
        else output_dir / "tier2"
    )
    if args.no_cold_start_prior:
        initial_ratings = None
    else:
        initial_ratings = (
            cold_start_priors.in_corpus_initial_ratings_soft(
                matches_df,
                maps_df,
                player_map_stats_df,
                tier2_dir,
                context="train_model_form",
            )
        )
    fit = fit_model_form(
        name,
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        player_map_stats_df,
        initial_ratings=initial_ratings,
        map_scope_policy=args.map_scope,
    )
    if args.artifact_dir is None:
        version_dir = output_dir / args.version
    else:
        version_dir = Path(args.artifact_dir)
        live_dir = (output_dir / args.version).resolve()
        if version_dir.resolve() == live_dir:
            raise ValueError(
                "--artifact-dir must not resolve to the live model "
                f"directory {live_dir}"
            )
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
        model_form_artifact(name, map_scope_policy=args.map_scope),
    )
    logger.info(
        "trained model form %s on %d maps: converged=%s T=%.6f T_c=%s "
        "cold_start_priors=%d",
        name,
        fit.model.n_train,
        fit.model.converged,
        fit.temperature,
        fit.cross_temperature,
        len(initial_ratings or {}),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
