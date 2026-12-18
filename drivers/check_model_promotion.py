"""P31 daily-retrain promotion gate (D4).

Decides whether freshly retrained candidate models may replace the
previously committed models, right after the trainers have run and before
``model_provenance`` is re-stamped. Two rules, both required:

1. **Convergence.** Each of the three fitted models
   (``ordinal_logit_model.json``, ``conditional_logit_ban_model.json``,
   ``conditional_logit_pick_model.json``) must carry ``"converged":
   true``; ``temperature_scaling_model.json`` and
   ``ordinal_bootstrap_replicates.json`` must exist and parse as JSON.
2. **Held-out comparison.** Score the candidate ordinal model and the
   snapshot baseline on the current M10 **test** split (both are out of
   sample on it). The candidate passes only if its mean per-map log loss
   and RPS each stay within tolerance of the baseline's. The tolerance
   exists because new data can legitimately make the test split harder;
   a larger regression signals a bug, not a slightly different dataset.

The decision and the numbers are written to the gitignored
``<output_dir>/<version>/promotion_report.json`` (never tracked).

Exit codes:

- ``0`` — promotion passed.
- ``4`` — promotion failed (a convergence rule, or a held-out regression
  beyond tolerance).
- ``2`` — a required candidate file is missing.
- Any other failure (malformed model/report JSON, an unreadable table, a
  scoring error) raises, so the process exits nonzero and the pipeline
  stops.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from drivers import evaluate
from evaluation import harness
from models import ordinal_logit
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The tolerated held-out regression (D4.3). New data can make the test
# split harder, so a small regression is allowed; a larger one is treated
# as a bug and rejects the retrain.
LOG_LOSS_TOLERANCE = 0.02
RPS_TOLERANCE = 0.005

# The three fitted models whose ``converged`` flag is checked.
CONVERGED_MODEL_FILENAMES = (
    "ordinal_logit_model.json",
    "conditional_logit_ban_model.json",
    "conditional_logit_pick_model.json",
)

# The two remaining candidate artifacts that must merely exist and parse.
TEMPERATURE_FILENAME = "temperature_scaling_model.json"
REPLICATES_FILENAME = "ordinal_bootstrap_replicates.json"

# Every candidate artifact the promotion gate requires, in one tuple.
REQUIRED_CANDIDATE_FILENAMES = (
    *CONVERGED_MODEL_FILENAMES,
    TEMPERATURE_FILENAME,
    REPLICATES_FILENAME,
)


def check_convergence(model_dir) -> list[str]:
    """Return the convergence-rule failure reasons for a model directory.

    Each of the three fitted models must parse as JSON and carry a true
    ``converged`` flag; the temperature and replicates artifacts must
    exist. Every failure contributes one human-readable reason string to
    the returned list (empty means convergence passes). Missing files are
    reported here so the function is self-contained and directly
    testable; :func:`main` additionally returns exit 2 *before* calling
    this when a required candidate file is missing, so in the pipeline a
    missing file is a usage-style error rather than a promotion failure.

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
    for name in (TEMPERATURE_FILENAME, REPLICATES_FILENAME):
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
    per-map log loss and RPS plus the held-out map count.

    Args:
        model_dict: A parsed ordinal-logit model dict (as produced by
            ``json.loads`` of ``ordinal_logit_model.json``).
        tables: A 5-tuple ``(matches_df, maps_df, labels_df, splits_df,
            player_map_stats_df)`` loaded from the same version — the
            re-keyed matches table and the raw maps/labels/splits/
            player_map_stats tables, exactly as ``drivers/evaluate.py``
            loads them.

    Returns:
        A dict with ``log_loss`` (float), ``rps`` (float) and
        ``n_test_maps`` (int).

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
    }


def decide(baseline: dict | None, candidate: dict) -> tuple[bool, list[str]]:
    """Apply the held-out pass rule to baseline/candidate score dicts (D4.3).

    With a ``None`` baseline (the first-ever retrain) the comparison is
    skipped and the decision passes. Otherwise the candidate fails if its
    mean log loss exceeds the baseline's by more than
    :data:`LOG_LOSS_TOLERANCE`, or its mean RPS exceeds the baseline's by
    more than :data:`RPS_TOLERANCE`.

    Args:
        baseline: The baseline score dict from :func:`score_ordinal`, or
            ``None`` to skip the comparison.
        candidate: The candidate score dict from :func:`score_ordinal`.

    Returns:
        A ``(passed, reasons)`` tuple; ``reasons`` is empty on pass and
        holds one string per failed rule otherwise.

    Raises:
        Nothing.
    """
    if baseline is None:
        return True, []
    reasons: list[str] = []
    if candidate["log_loss"] > baseline["log_loss"] + LOG_LOSS_TOLERANCE:
        reasons.append(
            f"log_loss regressed: candidate {candidate['log_loss']:.4f} "
            f"vs baseline {baseline['log_loss']:.4f} "
            f"(tolerance {LOG_LOSS_TOLERANCE})"
        )
    if candidate["rps"] > baseline["rps"] + RPS_TOLERANCE:
        reasons.append(
            f"rps regressed: candidate {candidate['rps']:.4f} "
            f"vs baseline {baseline['rps']:.4f} "
            f"(tolerance {RPS_TOLERANCE})"
        )
    return (not reasons, reasons)


def write_report_atomic(path, report: dict) -> None:
    """Write the promotion report atomically (D4).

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
        ``output_dir`` (default ``"data"``) and ``baseline_dir``
        (required — the snapshot directory holding the previous models).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the daily-retrain promotion gate: convergence plus a "
            "held-out comparison against the snapshot baseline."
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the promotion gate end to end (D4).

    Checks the required candidate files exist (exit 2 otherwise), parses
    the temperature/replicates artifacts, collects convergence reasons,
    and returns 4 immediately on a convergence failure (writing a report
    with ``candidate``/``baseline`` null and ``n_test_maps`` 0, since a
    non-converged model is never scored). Otherwise it loads the five
    current tables, scores the candidate (and the baseline when present)
    on the test split, writes ``promotion_report.json``, logs one
    summary line, and returns 0 on pass or 4 on fail.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` (pass), ``4`` (fail) or ``2`` (missing candidate file).

    Raises:
        json.JSONDecodeError: If a model/report file is malformed.
        FileNotFoundError: If a required table is missing (propagated
            from :func:`drivers.evaluate` loaders).
        ValueError / KeyError: Propagated from scoring on a bad model or
            an empty test split.
        OSError / TypeError: If the report cannot be written.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    output_dir = Path(args.output_dir)
    model_dir = output_dir / args.version

    missing = [
        name
        for name in REQUIRED_CANDIDATE_FILENAMES
        if not (model_dir / name).exists()
    ]
    if missing:
        logger.error(
            "missing candidate model file(s) in %s: %s",
            model_dir,
            missing,
        )
        return 2

    # Enforce "temperature/replicates must parse as JSON" (the converge
    # models are parsed inside check_convergence).
    for name in (TEMPERATURE_FILENAME, REPLICATES_FILENAME):
        json.loads((model_dir / name).read_text(encoding="utf-8"))

    reasons = check_convergence(model_dir)

    tolerances = {
        "log_loss": LOG_LOSS_TOLERANCE,
        "rps": RPS_TOLERANCE,
    }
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
            "tolerances": tolerances,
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

    candidate_dict = json.loads(
        (model_dir / "ordinal_logit_model.json").read_text(encoding="utf-8")
    )
    candidate_score = score_ordinal(candidate_dict, tables)

    baseline_path = Path(args.baseline_dir) / "ordinal_logit_model.json"
    baseline_block = None
    if baseline_path.exists():
        baseline_dict = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_score = score_ordinal(baseline_dict, tables)
        baseline_block = {
            "log_loss": baseline_score["log_loss"],
            "rps": baseline_score["rps"],
            "n_train": baseline_dict["n_train"],
        }
        _, cmp_reasons = decide(baseline_score, candidate_score)
        reasons.extend(cmp_reasons)

    candidate_block = {
        "log_loss": candidate_score["log_loss"],
        "rps": candidate_score["rps"],
        "n_train": candidate_dict["n_train"],
    }
    report = {
        "passed": not reasons,
        "reasons": reasons,
        "n_test_maps": candidate_score["n_test_maps"],
        "baseline": baseline_block,
        "candidate": candidate_block,
        "tolerances": tolerances,
    }
    write_report_atomic(model_dir / "promotion_report.json", report)
    logger.info(
        "promotion gate: passed=%s reasons=%s n_test_maps=%d "
        "candidate(log_loss=%.4f rps=%.4f) baseline=%s",
        report["passed"],
        reasons,
        candidate_score["n_test_maps"],
        candidate_score["log_loss"],
        candidate_score["rps"],
        baseline_block,
    )
    return 0 if report["passed"] else 4


if __name__ == "__main__":
    sys.exit(main())
