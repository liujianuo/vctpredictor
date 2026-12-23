"""P31 promotion gate: noise-aware paired rule + force (D1/D2/D5).

Decides whether freshly retrained candidate models may replace the
previously committed models, right after the trainers have run and before
``model_provenance`` is re-stamped. Two rules, both required:

1. **Convergence.** Each of the three fitted models
   (``ordinal_logit_model.json``, ``conditional_logit_ban_model.json``,
   ``conditional_logit_pick_model.json``) must carry ``"converged":
   true``; ``temperature_scaling_model.json`` must exist and parse as
   JSON, and so must ``ordinal_bootstrap_replicates.json`` unless the
   candidate is a model-form directory (it carries ``model_form.json``
   and ships no replicates).
2. **Paired, noise-aware held-out comparison.** Score the candidate and
   baseline served models on the current M10 **test** split (model-form
   directories through :func:`drivers.evaluate.model_form_model_fn_from_dir`,
   raw directories through the ordinal path), then join
   the two per-map score frames on ``(match_id, map_index)`` and compare
   each map's two scores. For each metric (log loss, RPS) the candidate
   fails only when the mean per-map difference exceeds
   ``max(floor, Z * paired SE)`` — so an unchanged-code retrain on a
   slightly larger dataset is not rejected by random sampling noise. The
   floor (log loss 0.01, RPS 0.005) still catches a real regression even
   when the paired SE is near zero.

The decision and the numbers are written to the gitignored
``<output_dir>/<version>/promotion_report.json`` (never tracked). A
missing baseline (the first-ever retrain) skips the comparison and
records ``"paired": null``.

``--force`` overrides a metric-only failure (still scores, still writes
the would-be reasons, sets ``forced: true`` and exits 0); a convergence
failure is never overridden and still exits 4.

Exit codes:

- ``0`` — promotion passed (including a forced metric-only override).
- ``4`` — promotion failed (a convergence rule, or a held-out regression
  beyond the paired threshold with no ``--force``).
- ``2`` — a required candidate file is missing.
- Any other failure (malformed model/report JSON, an unreadable table, a
  scoring error) raises, so the process exits nonzero and the pipeline
  stops.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from drivers import cold_start_priors, evaluate
from evaluation import harness
from models import ordinal_logit
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The paired rule's noise multiplier (D1): a mean per-map difference must
# exceed max(floor, Z * paired_SE) to reject.
Z = 2.0

# The per-metric floor below the paired threshold (D1). A real regression
# still fails even when the paired SE collapses to near zero.
LOG_LOSS_FLOOR = 0.01
RPS_FLOOR = 0.005

# The two comparison metrics, in report order.
METRICS = ("log_loss", "rps")

# The per-metric floor, keyed by metric name.
FLOORS = {"log_loss": LOG_LOSS_FLOOR, "rps": RPS_FLOOR}

# The identifying columns the two per-map score frames are joined on.
KEY_COLUMNS = ("match_id", "map_index")

# The three fitted models whose ``converged`` flag is checked.
CONVERGED_MODEL_FILENAMES = (
    "ordinal_logit_model.json",
    "conditional_logit_ban_model.json",
    "conditional_logit_pick_model.json",
)

# The two remaining candidate artifacts that must merely exist and parse.
TEMPERATURE_FILENAME = "temperature_scaling_model.json"
REPLICATES_FILENAME = "ordinal_bootstrap_replicates.json"

# The model-form sidecar; its presence switches the gate to model-form
# mode (no replicates required; the served model-form closure is scored).
MODEL_FORM_FILENAME = "model_form.json"

# Every candidate artifact the promotion gate requires, in one tuple.
REQUIRED_CANDIDATE_FILENAMES = (
    *CONVERGED_MODEL_FILENAMES,
    TEMPERATURE_FILENAME,
    REPLICATES_FILENAME,
)


def required_candidate_filenames(model_dir) -> tuple[str, ...]:
    """Return the candidate filenames required for a model directory.

    A directory carrying ``model_form.json`` is in model-form mode: it
    needs the three converged-fit models, the temperature artifact and
    the sidecar, and must not require bootstrap replicates. Every other
    directory keeps the historical requirement list including
    ``ordinal_bootstrap_replicates.json``.

    Args:
        model_dir: The candidate model directory (path-like).

    Returns:
        A tuple of required filenames for the directory's mode.

    Raises:
        Nothing.
    """
    model_dir = Path(model_dir)
    if (model_dir / MODEL_FORM_FILENAME).exists():
        return (
            *CONVERGED_MODEL_FILENAMES,
            TEMPERATURE_FILENAME,
            MODEL_FORM_FILENAME,
        )
    return REQUIRED_CANDIDATE_FILENAMES


def check_convergence(model_dir) -> list[str]:
    """Return the convergence-rule failure reasons for a model directory.

    Each of the three fitted models must parse as JSON and carry a true
    ``converged`` flag; the temperature artifact must exist, and so must
    the replicates artifact in raw mode (skipped in model-form mode,
    where ``model_form.json`` is present instead). Every failure
    contributes one human-readable reason string to the returned list
    (empty means convergence passes). Missing files are reported here so
    the function is self-contained and directly testable; :func:`main`
    additionally returns exit 2 *before* calling this when a required
    candidate file is missing, so in the pipeline a missing file is a
    usage-style error rather than a promotion failure.

    Args:
        model_dir: The directory holding the candidate model JSON files
            (path-like).

    Returns:
        A list of reason strings (possibly empty).

    Raises:
        json.JSONDecodeError: If one of the three fitted models exists
            but is not valid JSON (propagated from :func:`json.loads`).
        OSError: If one of the files exists but cannot be read.
    """
    reasons: list[str] = []
    model_dir = Path(model_dir)
    for name in CONVERGED_MODEL_FILENAMES:
        path = model_dir / name
        if not path.exists():
            reasons.append(f"{name} is missing")
            continue
        model = json.loads(path.read_text(encoding="utf-8"))
        if not model.get("converged", False):
            reasons.append(f"{name} has converged=false")
    extras = (
        (TEMPERATURE_FILENAME, MODEL_FORM_FILENAME)
        if (model_dir / MODEL_FORM_FILENAME).exists()
        else (TEMPERATURE_FILENAME, REPLICATES_FILENAME)
    )
    for name in extras:
        if not (model_dir / name).exists():
            reasons.append(f"{name} is missing")
    return reasons


def score_ordinal(model_dict: dict, tables) -> dict:
    """Score one ordinal-logit model on the current M10 test split.

    Builds the held-out ``test`` map table via
    :func:`evaluation.harness.build_held_out_maps`, wraps the model with
    :func:`models.ordinal_logit.make_model_fn` (closing over the current
    ``player_map_stats`` table), scores every held-out map with
    :func:`evaluation.harness.score_held_out_maps`, and returns the mean
    per-map log loss and RPS, the held-out map count, and the full
    per-map score frame.

    Args:
        model_dict: A parsed ordinal-logit model dict (as produced by
            ``json.loads`` of ``ordinal_logit_model.json``).
        tables: A 5-tuple ``(matches_df, maps_df, labels_df, splits_df,
            player_map_stats_df)`` loaded from the same version — the
            re-keyed matches table and the raw maps/labels/splits/
            player_map_stats tables, exactly as ``drivers/evaluate.py``
            loads them.

    Returns:
        A dict with ``log_loss`` (float mean), ``rps`` (float mean),
        ``n_test_maps`` (int) and ``frame`` (the per-map scored
        ``pandas.DataFrame`` from
        :func:`evaluation.harness.score_held_out_maps`).

    Raises:
        ValueError / KeyError: Propagated from
            :func:`evaluation.harness.build_held_out_maps` /
            :func:`evaluation.harness.score_held_out_maps` /
            :func:`models.ordinal_logit.from_dict` /
            :func:`models.ordinal_logit.make_model_fn` (an empty test
            split, a missing column, a malformed model, or a scoring
            failure).
    """
    matches_df, maps_df, labels_df, splits_df, player_map_stats_df = tables
    held_out = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df, split="test"
    )
    model = ordinal_logit.from_dict(model_dict)
    model_fn = ordinal_logit.make_model_fn(model, player_map_stats_df)
    scored = harness.score_held_out_maps(
        model_fn, held_out, matches_df, maps_df
    )
    return {
        "log_loss": float(scored["log_loss"].mean()),
        "rps": float(scored["rps"].mean()),
        "n_test_maps": len(scored),
        "frame": scored,
    }


def score_model_dir(model_dir, tables, *, initial_ratings=None) -> dict:
    """Score one model directory's served model on the M10 test split.

    Dispatches on the presence of ``model_form.json`` in ``model_dir``.
    A model-form directory scores the closure returned by
    :func:`drivers.evaluate.model_form_model_fn_from_dir` (its served
    extended-feature model, including the decision-E staleness check
    and any cross temperature); any other directory uses the raw
    ordinal path in :func:`score_ordinal`.

    Args:
        model_dir: The model directory holding the artifacts (path-like).
        tables: A 5-tuple ``(matches_df, maps_df, labels_df, splits_df,
            player_map_stats_df)`` loaded from the same version.
        initial_ratings: Optional mapping from feature key to a
            cold-start starting Elo (M55c2, keyword-only; default
            ``None``), passed to
            :func:`drivers.evaluate.model_form_model_fn_from_dir` on a
            model-form directory when non-empty. ``None`` or empty is
            bit-identical to today. The raw ordinal path ignores it.

    Returns:
        A dict with ``log_loss``, ``rps``, ``n_test_maps`` and
        ``frame`` — the same shape as :func:`score_ordinal`.

    Raises:
        FileNotFoundError: If the directory lacks the ordinal or
            temperature artifact needed by its mode.
        ValueError / KeyError: Propagated from model loading,
            :func:`drivers.evaluate.model_form_model_fn_from_dir`,
            :func:`score_ordinal` or the held-out scoring helpers.
        TypeError: If ``initial_ratings`` is not a mapping or has a
            non-string key (propagated from
            :func:`drivers.evaluate.model_form_model_fn_from_dir`).
    """
    model_dir = Path(model_dir)
    if (model_dir / MODEL_FORM_FILENAME).exists():
        (
            matches_df,
            maps_df,
            labels_df,
            splits_df,
            player_map_stats_df,
        ) = tables
        if initial_ratings:
            model_fn = evaluate.model_form_model_fn_from_dir(
                model_dir,
                player_map_stats_df,
                initial_ratings=initial_ratings,
            )
        else:
            model_fn = evaluate.model_form_model_fn_from_dir(
                model_dir, player_map_stats_df
            )
        held_out = harness.build_held_out_maps(
            matches_df, maps_df, labels_df, splits_df, split="test"
        )
        scored = harness.score_held_out_maps(
            model_fn, held_out, matches_df, maps_df
        )
        return {
            "log_loss": float(scored["log_loss"].mean()),
            "rps": float(scored["rps"].mean()),
            "n_test_maps": len(scored),
            "frame": scored,
        }
    model_dict = json.loads(
        (model_dir / "ordinal_logit_model.json").read_text(
            encoding="utf-8"
        )
    )
    return score_ordinal(model_dict, tables)


def compute_paired(baseline_frame, candidate_frame) -> dict:
    """Compute per-metric paired mean/SE/threshold for two score frames.

    Joins the baseline and candidate per-map frames on
    :data:`KEY_COLUMNS` (``match_id``, ``map_index``) — never by row
    order — after asserting both frames carry exactly the same key set.
    For each metric the per-map difference ``candidate - baseline`` gives
    the mean difference, the paired standard error
    (``std(ddof=1) / sqrt(n)``, or ``0.0`` when ``n < 2``) and the
    rejection threshold ``max(floor, Z * se)`` (D1).

    Args:
        baseline_frame: The baseline per-map score frame (needs
            ``match_id``, ``map_index`` and the metric columns).
        candidate_frame: The candidate per-map score frame (same shape).

    Returns:
        A dict ``{metric: {"mean_diff": float, "se": float,
        "threshold": float}}`` for each metric in :data:`METRICS`.

    Raises:
        ValueError: If the two frames' ``(match_id, map_index)`` key
            sets differ.
        KeyError: If a frame lacks ``match_id``, ``map_index`` or a
            metric column (propagated from pandas).
    """
    base_keys = set(
        zip(
            baseline_frame["match_id"].tolist(),
            baseline_frame["map_index"].tolist(),
        )
    )
    cand_keys = set(
        zip(
            candidate_frame["match_id"].tolist(),
            candidate_frame["map_index"].tolist(),
        )
    )
    if base_keys != cand_keys:
        raise ValueError(
            "baseline and candidate per-map frames disagree on their "
            f"(match_id, map_index) key sets: {len(base_keys)} vs "
            f"{len(cand_keys)} rows"
        )
    merged = baseline_frame.merge(
        candidate_frame, on=list(KEY_COLUMNS), suffixes=("_base", "_cand")
    )
    paired: dict = {}
    for metric in METRICS:
        diff = merged[f"{metric}_cand"] - merged[f"{metric}_base"]
        n = len(diff)
        mean_diff = float(diff.mean())
        se = float(diff.std(ddof=1)) / math.sqrt(n) if n >= 2 else 0.0
        threshold = max(FLOORS[metric], Z * se)
        paired[metric] = {
            "mean_diff": mean_diff,
            "se": se,
            "threshold": threshold,
        }
    return paired


def decide(paired: dict | None) -> tuple[bool, list[str]]:
    """Apply the paired pass rule to a :func:`compute_paired` result.

    With a ``None`` paired result (no baseline) the comparison is skipped
    and the decision passes. Otherwise each metric fails when its mean
    per-map difference exceeds its threshold (``max(floor, Z * se)``).

    Args:
        paired: The dict returned by :func:`compute_paired`, or ``None``
            to skip the comparison.

    Returns:
        A ``(passed, reasons)`` tuple; ``reasons`` is empty on pass and
        holds one string per failed metric (naming the mean diff, SE and
        threshold) otherwise.

    Raises:
        Nothing.
    """
    if paired is None:
        return True, []
    reasons: list[str] = []
    for metric in METRICS:
        stats = paired[metric]
        if stats["mean_diff"] > stats["threshold"]:
            reasons.append(
                f"{metric} regressed: mean_diff {stats['mean_diff']:.4f} "
                f"SE {stats['se']:.4f} threshold {stats['threshold']:.4f}"
            )
    return (not reasons, reasons)


def write_report_atomic(path, report: dict) -> None:
    """Write the promotion report atomically (D2).

    Serializes with ``json.dumps(report, indent=2, sort_keys=True)``,
    writes to a temp file in the same directory, fsyncs, and
    ``os.replace``s onto the target with ``finally`` cleanup.

    Args:
        path: The destination report path; its parent directory is
            created if missing.
        report: The report dict to write.

    Returns:
        None.

    Raises:
        TypeError: If the report is not JSON-serializable.
        OSError: If the directory/temp file cannot be created or the
            ``os.replace`` fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2, sort_keys=True) + "\n"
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the check_model_promotion.py command line.

    Args:
        argv: The argument list to parse; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (default ``"v1"``),
        ``output_dir`` (default ``"data"``), ``baseline_dir`` (required —
        the snapshot directory holding the previous models), ``force``
        (``bool``, default ``False`` — override a metric-only failure),
        ``tier2_dir`` (``str | None``, default ``None`` meaning
        ``<output_dir>/tier2``) and ``no_cold_start_prior`` (``bool``
        flag).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the daily-retrain promotion gate: convergence plus a "
            "noise-aware paired comparison against the snapshot baseline."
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
        "--baseline-dir",
        required=True,
        help=(
            "directory holding the snapshot baseline ordinal_logit_model.json "
            "to compare against"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "override a metric-only failure (convergence failures still "
            "reject); the report records forced=true"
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
            "score flat (skip the M55c2 in-corpus cold-start priors)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the promotion gate end to end (D1/D2/D5).

    Checks the mode-appropriate required candidate files exist (exit 2
    otherwise; a directory with ``model_form.json`` needs no replicates),
    validates the sidecar and parses the temperature (and replicates in
    raw mode) artifacts, collects convergence reasons, and returns 4
    immediately on a convergence failure (writing a report with
    ``candidate``/``baseline`` null, ``paired`` null, ``n_test_maps`` 0,
    ``forced`` false and ``model_form`` — a non-converged model is never
    scored, and ``--force`` never overrides convergence). Otherwise it
    loads the five current tables, scores the candidate (and the
    baseline when present) on the test split via :func:`score_model_dir`,
    applies the paired rule, writes ``promotion_report.json`` (with the
    additive ``model_form`` name or null and the additive
    ``cold_start_priors`` applied/count block), logs one summary line,
    and
    returns 0 on pass (or a forced metric-only override) or 4 on fail.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` (pass or forced override), ``4`` (fail) or ``2`` (missing
        candidate file).

    Raises:
        json.JSONDecodeError: If a model/report file is malformed.
        FileNotFoundError: If a required table is missing (propagated
            from :func:`drivers.evaluate` loaders).
        ValueError / KeyError: Propagated from scoring on a bad model, an
            empty test split, or a paired key-set mismatch.
        OSError / TypeError: If the report cannot be written.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    output_dir = Path(args.output_dir)
    model_dir = output_dir / args.version

    required_names = required_candidate_filenames(model_dir)
    missing = [
        name
        for name in required_names
        if not (model_dir / name).exists()
    ]
    if missing:
        logger.error(
            "missing candidate model file(s) in %s: %s",
            model_dir,
            missing,
        )
        return 2

    model_form_artifact = evaluate.load_model_form_artifact(
        output_dir, args.version
    )
    model_form_name = (
        model_form_artifact["model_form"]["name"]
        if model_form_artifact is not None
        else None
    )

    # Enforce "temperature/replicates must parse as JSON" (the converge
    # models are parsed inside check_convergence). Model-form mode has
    # no replicates artifact.
    json_checks = [TEMPERATURE_FILENAME]
    if model_form_artifact is None:
        json_checks.append(REPLICATES_FILENAME)
    for name in json_checks:
        json.loads((model_dir / name).read_text(encoding="utf-8"))

    rule = {
        "z": Z,
        "floors": {"log_loss": LOG_LOSS_FLOOR, "rps": RPS_FLOOR},
    }
    reasons = check_convergence(model_dir)
    if reasons:
        # A non-converged model is rejected before scoring: scoring it
        # would run a broken model over the test split, and the synthetic
        # non-convergence tests exercise this path without real tables.
        report = {
            "passed": False,
            "reasons": reasons,
            "n_test_maps": 0,
            "baseline": None,
            "candidate": None,
            "rule": rule,
            "paired": None,
            "forced": False,
            "model_form": model_form_name,
            "cold_start_priors": {"applied": False, "n_keys": 0},
        }
        write_report_atomic(model_dir / "promotion_report.json", report)
        logger.info(
            "promotion gate: passed=False reasons=%s (convergence failed; "
            "no scoring)",
            reasons,
        )
        return 4

    matches_df = evaluate.load_feature_matches_table(output_dir, args.version)
    maps_df = evaluate.load_maps_table(output_dir, args.version)
    labels_df = evaluate.load_labels_table(output_dir, args.version)
    splits_df = evaluate.load_splits_table(output_dir, args.version)
    player_map_stats_df = evaluate.load_player_map_stats_table(
        output_dir, args.version
    )
    tables = (matches_df, maps_df, labels_df, splits_df, player_map_stats_df)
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
                context="check_model_promotion",
            )
        )
    cold_start_block = {
        "applied": bool(initial_ratings),
        "n_keys": len(initial_ratings or {}),
    }

    candidate_dict = json.loads(
        (model_dir / "ordinal_logit_model.json").read_text(encoding="utf-8")
    )
    candidate_score = score_model_dir(
        model_dir, tables, initial_ratings=initial_ratings
    )
    candidate_block = {
        "log_loss": candidate_score["log_loss"],
        "rps": candidate_score["rps"],
        "n_train": candidate_dict["n_train"],
    }

    baseline_dir = Path(args.baseline_dir)
    baseline_path = baseline_dir / "ordinal_logit_model.json"
    baseline_block = None
    paired = None
    if baseline_path.exists():
        baseline_dict = json.loads(
            baseline_path.read_text(encoding="utf-8")
        )
        baseline_score = score_model_dir(
            baseline_dir, tables, initial_ratings=initial_ratings
        )
        baseline_block = {
            "log_loss": baseline_score["log_loss"],
            "rps": baseline_score["rps"],
            "n_train": baseline_dict["n_train"],
        }
        paired = compute_paired(
            baseline_score["frame"], candidate_score["frame"]
        )
        _, metric_reasons = decide(paired)
        reasons = metric_reasons

    forced = args.force
    passed = not reasons or forced
    if forced and reasons:
        logger.warning(
            "promotion forced: overriding metric failure(s): %s", reasons
        )

    report = {
        "passed": passed,
        "reasons": reasons,
        "n_test_maps": candidate_score["n_test_maps"],
        "baseline": baseline_block,
        "candidate": candidate_block,
        "rule": rule,
        "paired": paired,
        "forced": forced,
        "model_form": model_form_name,
        "cold_start_priors": cold_start_block,
    }
    write_report_atomic(model_dir / "promotion_report.json", report)
    logger.info(
        "promotion gate: passed=%s forced=%s reasons=%s n_test_maps=%d "
        "candidate(log_loss=%.4f rps=%.4f) baseline=%s",
        passed,
        forced,
        reasons,
        candidate_score["n_test_maps"],
        candidate_score["log_loss"],
        candidate_score["rps"],
        baseline_block,
    )
    return 0 if passed else 4


if __name__ == "__main__":
    sys.exit(main())
