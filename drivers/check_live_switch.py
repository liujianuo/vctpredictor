"""One-time P38 live-switch gate: world vs v1 on common EMEA maps.

Compares the live v1 recipe (the 13-feature, unweighted, L2 1.0
``ordinal_logit`` with an out-of-fold temperature) against the adopted
all-region ``world`` model form on their common EMEA held-out maps and
known-veto series, then applies a pre-registered decision rule. The
driver is offline (no network access) and writes only its JSON report;
it never writes models, artifacts or any ``data/`` file.

Pre-registered decision rule (recorded verbatim in the report under
``decision_rule``): BLOCK if the ``map_log_loss`` point delta
(candidate minus baseline) is greater than ``+tolerance``, or if its
paired match-clustered bootstrap 95% CI low is greater than 0 (the
candidate is significantly worse on EMEA); otherwise PASS. RPS, binary
log loss and series metrics are informational only.

Exit codes: ``0`` for PASS, ``4`` for BLOCK, and ``2`` for a usage or
report-path guard error. Other failures raise and propagate.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

from drivers import evaluate_full_retrain as efr
from drivers import evaluate_region_splits as region_driver
from evaluation import region_splits
from features import elo
from utils import asof

logger = logging.getLogger(__name__)

# Module-level aliases keep the driver's seams patchable in tests while
# reusing evaluate_full_retrain's helpers unchanged.
load_scope = efr.load_scope
run_arms = efr.run_arms
common_start_date = efr.common_start_date
common_eval_keys = efr.common_eval_keys
_restrict_to_common = efr._restrict_to_common
_arm_row_losses = efr._arm_row_losses
_score_arm = efr._score_arm
_score_series = efr._score_series
_common_series_ids = efr._common_series_ids
_filter_series_common = efr._filter_series_common
_git_head = efr._git_head

_PASS = "PASS"
_BLOCK = "BLOCK"
_BOOTSTRAP_METRICS = (
    "map_log_loss",
    "map_rps",
    "map_binary_log_loss",
)
_DEFAULT_TOLERANCE = 0.005
_DEFAULT_DRAWS = 2000
_DEFAULT_SEED = 120


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the check_live_switch.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``output_dir`` (``str``, default
        ``"data"``), ``baseline`` (``str``, default ``"v1"``),
        ``candidate`` (``str``, default ``"world"``), ``report_path``
        (``str``; default
        ``<output-dir>/<candidate>/live_switch_gate.json``),
        ``eval_start`` (``str``, default
        :data:`evaluation.region_splits.DEFAULT_EVAL_START`),
        ``refit_days`` (``int``, default 7), ``bootstrap_draws``
        (``int``, default 2000), ``seed`` (``int``, default 120) and
        ``tolerance`` (``float``, default 0.005).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior),
            including a report path ending in ``_model.json`` or
            resolving inside ``<output-dir>/v1`` (or ``v2``), a
            non-positive draw count or refit window, or an unparseable
            ``--eval-start``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "One-time P38 live-switch gate comparing the world model "
            "with the v1 recipe on common EMEA held-out maps."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help=(
            "parent directory the version subdirectories live under "
            "(default: data)"
        ),
    )
    parser.add_argument(
        "--baseline",
        default="v1",
        help="baseline dataset version (default: v1)",
    )
    parser.add_argument(
        "--candidate",
        default="world",
        help="candidate dataset version (default: world)",
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help=(
            "output JSON report path (default: "
            "<output-dir>/<candidate>/live_switch_gate.json; must not "
            "end in _model.json and must not resolve inside v1)"
        ),
    )
    parser.add_argument(
        "--eval-start",
        default=region_splits.DEFAULT_EVAL_START,
        help=(
            "first window grid date (default: "
            f"{region_splits.DEFAULT_EVAL_START})"
        ),
    )
    parser.add_argument(
        "--refit-days",
        type=int,
        default=region_splits.DEFAULT_REFIT_DAYS,
        help="window length in days (default: 7)",
    )
    parser.add_argument(
        "--bootstrap-draws",
        type=int,
        default=_DEFAULT_DRAWS,
        help=f"bootstrap draw count (default: {_DEFAULT_DRAWS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=_DEFAULT_SEED,
        help=f"bootstrap RNG seed (default: {_DEFAULT_SEED})",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=_DEFAULT_TOLERANCE,
        help=(
            "largest allowed map log loss point regression "
            f"(default: {_DEFAULT_TOLERANCE})"
        ),
    )
    args = parser.parse_args(argv)
    try:
        asof.parse_query_date(args.eval_start)
    except (TypeError, ValueError) as exc:
        parser.error(f"invalid --eval-start {args.eval_start!r}: {exc}")
    if int(args.refit_days) < 1:
        parser.error("--refit-days must be at least 1")
    if int(args.bootstrap_draws) < 1:
        parser.error("--bootstrap-draws must be at least 1")
    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative")
    if args.report_path is None:
        args.report_path = str(
            Path(args.output_dir)
            / args.candidate
            / "live_switch_gate.json"
        )
    if Path(args.report_path).name.endswith("_model.json"):
        parser.error(
            "--report-path must not end in '_model.json' (this "
            "driver writes no model artifacts)"
        )
    try:
        efr._guard_path(args.report_path, args.output_dir)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def build_scope(
    output_dir: Path, version: str, *, baseline: bool
) -> dict:
    """Load one dataset scope, optionally overriding to the v1 recipe.

    The candidate scope is the adopted model-form scope returned by
    :func:`drivers.evaluate_full_retrain.load_scope`. The baseline
    scope uses the same loaded tables and feature rows but replaces the
    model config with the live v1 recipe: the 13-feature unweighted
    design matrix at ``l2_lambda = 1.0`` with the default region-offset
    prior SD, evaluated once into ``X``.

    Args:
        output_dir: The parent directory the version subdirectory
            lives under.
        version: The dataset version subdirectory name.
        baseline: When ``True``, override the config and design matrix
            with the v1 live recipe; when ``False`` keep the adopted
            world scope.

    Returns:
        The scope dict from :func:`load_scope`, with ``config`` and
        ``X`` replaced for the baseline recipe.

    Raises:
        FileNotFoundError: If any input table is missing (propagated
            from :func:`load_scope`).
        ValueError / KeyError: If a feature or table validation fails
            (propagated from :func:`load_scope` or the feature fn).
    """
    scope = load_scope(output_dir, version)
    if not baseline:
        return scope
    config = region_driver.make_sd_config(
        elo.REGION_OFFSET_PRIOR_SD,
        1.0,
        scope["matches_df"],
        scope["maps_df"],
        scope["pms_df"],
    )
    overridden = dict(scope)
    overridden["config"] = config
    overridden["X"] = config.feature_fn(scope["feature_rows"])
    return overridden


def decide(
    point: float, ci_low: float, tolerance: float
) -> tuple[str, str]:
    """Apply the pre-registered switch decision rule.

    Args:
        point: The candidate-minus-baseline ``map_log_loss`` point
            delta on the common EMEA held-out set.
        ci_low: The lower bound of its paired match-clustered bootstrap
            95% CI.
        tolerance: The largest allowed point regression.

    Returns:
        A ``(status, reason)`` tuple where ``status`` is ``"BLOCK"``
        when ``point > tolerance`` or ``ci_low > 0``, else ``"PASS"``,
        and ``reason`` is a one-line human description.

    Raises:
        Nothing; pure comparison and string formatting.
    """
    if point > tolerance:
        return (
            _BLOCK,
            (
                f"map_log_loss point delta {point:+.4f} > tolerance "
                f"+{tolerance:g}"
            ),
        )
    if ci_low > 0.0:
        return (
            _BLOCK,
            (
                f"map_log_loss point delta {point:+.4f} within "
                f"+{tolerance:g} but CI95 low {ci_low:+.4f} > 0"
            ),
        )
    return (
        _PASS,
        (
            f"map_log_loss point delta {point:+.4f} <= tolerance "
            f"+{tolerance:g} and CI95 low {ci_low:+.4f} <= 0"
        ),
    )


def _decision_rule(tolerance: float) -> str:
    """Render the pre-registered decision rule text for the report.

    Args:
        tolerance: The configured point-regression tolerance.

    Returns:
        The rule text written verbatim under ``decision_rule``.

    Raises:
        Nothing; pure string formatting.
    """
    return (
        "BLOCK if map_log_loss point delta (candidate - baseline) > "
        f"+{tolerance:g}, or its CI95 low > 0 (candidate significantly "
        "worse on EMEA); otherwise PASS. RPS, binary LL and series "
        "metrics are informational only."
    )


def _score_scope(
    arm_result: dict,
    common_keys,
    common_series_ids,
    label: str,
) -> tuple[object, dict]:
    """Score one scope's temperature arm on the common set.

    Args:
        arm_result: One arm result dict from :func:`run_arms`.
        common_keys: The :func:`common_eval_keys` frame.
        common_series_ids: Sorted match ids with common series rows.
        label: The scope label used in error messages.

    Returns:
        A ``(merged, metrics)`` tuple where ``merged`` is the merged
        frame restricted to the common keys and ``metrics`` is
        ``{"map": ..., "series": ...}``.

    Raises:
        ValueError: If a common key is missing or series rows are
            misaligned (propagated from the full-retrain helpers).
        KeyError: If a required column is missing.
    """
    merged = _restrict_to_common(
        arm_result["merged"], common_keys, label, "temperature"
    )
    series_preds, series_rows = _filter_series_common(
        arm_result["series"],
        arm_result["series_eval_rows"],
        common_series_ids,
    )
    return merged, {
        "map": _score_arm(merged, "temperature"),
        "series": _score_series(series_preds, series_rows),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the live-switch gate end to end and write its report.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` when the decision is PASS and ``4`` when it is BLOCK;
        usage and report-path guard errors exit ``2`` through argparse.

    Raises:
        ValueError: If a common key is missing or outcomes disagree, or
            a scoring/bootstrap helper rejects its inputs.
        FileNotFoundError: If an input table is missing.
        KeyError: If a required table column is missing.
        OSError: If the report cannot be written.
    """
    start_time = time.perf_counter()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    report_path = Path(args.report_path)

    baseline_scope = build_scope(
        output_dir, args.baseline, baseline=True
    )
    candidate_scope = build_scope(
        output_dir, args.candidate, baseline=False
    )
    match_tables = {
        args.baseline: baseline_scope["matches_df"],
        args.candidate: candidate_scope["matches_df"],
    }
    common_start = common_start_date(
        match_tables, args.eval_start, int(args.refit_days)
    )
    all_windows = region_splits.build_windows(
        candidate_scope["matches_df"][
            ["match_id", "date"]
        ].reset_index(drop=True),
        args.eval_start,
        int(args.refit_days),
    )
    common_start_ts = asof.parse_query_date(common_start)
    windows = [
        window
        for window in all_windows
        if window.start >= common_start_ts
    ]
    feature_rows_by_scope = {
        args.baseline: baseline_scope["feature_rows"],
        args.candidate: candidate_scope["feature_rows"],
    }
    common_keys = common_eval_keys(
        feature_rows_by_scope, common_start
    )
    n_maps = len(common_keys)
    n_matches = len(
        set(common_keys["match_id"].astype(str).tolist())
    )
    common_series_ids = _common_series_ids(
        {
            args.baseline: baseline_scope,
            args.candidate: candidate_scope,
        },
        common_keys,
    )
    n_series = len(common_series_ids)

    arm_results: dict[str, dict] = {}
    metrics: dict[str, dict] = {}
    for label, scope in (
        (args.baseline, baseline_scope),
        (args.candidate, candidate_scope),
    ):
        arms = run_arms(scope, windows, True)
        merged, scope_metrics = _score_scope(
            arms["temperature"],
            common_keys,
            common_series_ids,
            label,
        )
        arm_results[label] = {"merged": merged}
        metrics[label] = scope_metrics

    baseline_merged = arm_results[args.baseline]["merged"]
    candidate_merged = arm_results[args.candidate]["merged"]
    baseline_losses = _arm_row_losses(baseline_merged, "temperature")
    candidate_losses = _arm_row_losses(candidate_merged, "temperature")
    match_ids = baseline_merged["match_id"].to_numpy()
    inverse, counts, idx = region_splits.make_cluster_draws(
        match_ids, int(args.bootstrap_draws), int(args.seed)
    )
    bootstrap: dict = {
        "n_rows": len(baseline_merged),
        "n_clusters": int(counts.shape[0]),
        "n_draws": int(args.bootstrap_draws),
    }
    for metric in _BOOTSTRAP_METRICS:
        bootstrap[metric] = region_splits.paired_bootstrap_delta(
            candidate_losses[metric],
            baseline_losses[metric],
            inverse,
            counts,
            idx,
        )
    point = bootstrap["map_log_loss"]["point"]
    ci_low = bootstrap["map_log_loss"]["ci95_low"]
    status, reason = decide(point, ci_low, args.tolerance)
    elapsed = float(time.perf_counter() - start_time)
    report = {
        "baseline": args.baseline,
        "candidate": args.candidate,
        "common_start": common_start,
        "n_maps": n_maps,
        "n_matches": n_matches,
        "n_series": n_series,
        "metrics": metrics,
        "bootstrap": bootstrap,
        "decision": status,
        "decision_reason": reason,
        "decision_detail": {
            "status": status,
            "reason": reason,
            "tolerance": float(args.tolerance),
            "map_log_loss_point": float(point),
            "map_log_loss_ci95_low": float(ci_low),
        },
        "decision_rule": _decision_rule(float(args.tolerance)),
        "git_head": _git_head(),
        "elapsed_seconds": elapsed,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "live-switch gate: %s — %s (n_maps=%d n_matches=%d "
        "n_series=%d point=%+.4f ci95_low=%+.4f elapsed_seconds=%.1f)",
        status,
        reason,
        n_maps,
        n_matches,
        n_series,
        point,
        ci_low,
        elapsed,
    )
    return 0 if status == _PASS else 4


if __name__ == "__main__":
    raise SystemExit(main())
