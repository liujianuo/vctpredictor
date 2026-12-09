"""P21a metrics summary driver — the I/O shell over
:mod:`presentation.metrics`.

Reads the five raw evaluation reports from ``data/<version>/``, maps
them through the pure :func:`presentation.metrics.build_metrics_summary`,
and writes the single committed ``metrics_summary.json`` that the export
embeds as the artifact's ``metrics`` block. It is a *reader and writer
of the committed summary*, never of the raw reports themselves: the raw
reports stay gitignored, and this driver is the one hand-run step that
curates them into the committed copy (README runbook).

Artifact written per run (scoped by dataset version):

- ``data/<version>/metrics_summary.json`` — the
  :func:`presentation.metrics.build_metrics_summary` dict, written with
  ``json.dumps(..., indent=2, sort_keys=True)`` plus a trailing newline
  (the repo-wide convention).

Exit codes:

- ``0`` — always. The hard failures are raises instead (a missing
  source report raises :class:`FileNotFoundError` naming the report and
  the driver that produces it), mirroring the rest of ``drivers/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from drivers import model_provenance
from presentation import metrics
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# Each source report and the command that (re)produces it, so a missing
# report's error tells the operator exactly what to run.
_PRODUCING_DRIVERS = {
    "conditional_logit_ban_evaluation_report.json": (
        "python -m drivers.evaluate_conditional_logit_ban"
    ),
    "conditional_logit_pick_evaluation_report.json": (
        "python -m drivers.evaluate_conditional_logit_pick"
    ),
    "eval_report_four_way_baseline.json": (
        "python -m drivers.evaluate --model four_way_baseline"
    ),
    "eval_report_ordinal_logit_temperature.json": (
        "python -m drivers.evaluate --model ordinal_logit_temperature"
    ),
    "series_evaluation_report.json": "python -m drivers.evaluate_series",
}


def _utc_now_iso() -> str:
    """Return the current UTC time as a ``Z``-less ISO seconds string.

    Matches ``generated_at``'s format exactly (``isoformat(timespec=
    "seconds")`` of a naive UTC datetime), so the summary's
    ``summarized_at`` reads the same way as the artifact it lands in.

    Returns:
        The UTC ``YYYY-MM-DDTHH:MM:SS`` string.

    Raises:
        Nothing.
    """
    now = datetime.now(timezone.utc).replace(  # noqa: UP017 — 3.10 parity
        tzinfo=None, microsecond=0
    )
    return now.isoformat(timespec="seconds")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the summarize_metrics.py command line.

    Args:
        argv: The argument list to parse; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (default ``"v1"``)
        and ``output_dir`` (default ``"data"``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behaviour).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Summarize the five raw evaluation reports into the single "
            "committed metrics_summary.json the export embeds."
        )
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="input/output subdirectory name under --output-dir "
        "(default: v1)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="parent directory the version subdirectory lives under "
        "(default: data)",
    )
    return parser.parse_args(argv)


def _read_reports(output_dir: Path, version: str) -> dict[str, Mapping]:
    """Read the five source reports, failing loudly on any missing file.

    Args:
        output_dir: The parent directory the version subdirectory lives
            under.
        version: The dataset version subdirectory name.

    Returns:
        A dict mapping each source-report filename to its parsed JSON.

    Raises:
        FileNotFoundError: If any source report is missing, with a
            message naming the report and the command that produces it.
        json.JSONDecodeError: If a report is not valid JSON (propagated
            unchanged).
        OSError: If a report cannot be read (propagated unchanged).
    """
    reports: dict[str, Mapping] = {}
    for filename in metrics.SOURCE_REPORTS:
        path = output_dir / version / filename
        if not path.exists():
            raise FileNotFoundError(
                f"source report {path} is missing; run "
                f"{_PRODUCING_DRIVERS[filename]}"
            )
        reports[filename] = json.loads(path.read_text(encoding="utf-8"))
    return reports


def main(argv: Sequence[str] | None = None) -> int:
    """Run the metrics summariser end to end.

    Logging is configured first. The five source reports are read, the
    model version is read softly via
    :func:`drivers.model_provenance.read_model_version`, the summary is
    built and validated (:func:`presentation.metrics.build_metrics_summary`
    then :func:`presentation.metrics.validate_metrics_summary`), the
    file is written as
    ``<output_dir>/<version>/metrics_summary.json``
    (``json.dumps(..., indent=2, sort_keys=True)`` plus a trailing
    newline), and one INFO summary line is logged.

    Args:
        argv: The argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        ``0`` always. The hard failures are raises that propagate to
        the caller.

    Raises:
        FileNotFoundError: If a source report is missing.
        json.JSONDecodeError: If a source report is not valid JSON.
        KeyError: If a source key path is missing from a report.
        TypeError: If a report node is not a mapping.
        ValueError: If a report value is malformed, or the assembled
            summary fails validation.
        OSError: If a report or the summary cannot be read/written.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )

    output_dir = Path(args.output_dir)
    reports = _read_reports(output_dir, args.version)
    model_version = model_provenance.read_model_version(
        output_dir, args.version
    )
    summarized_at = _utc_now_iso()

    summary = metrics.build_metrics_summary(
        reports,
        dataset_version=args.version,
        model_version=model_version,
        summarized_at=summarized_at,
    )
    metrics.validate_metrics_summary(summary)

    path = output_dir / args.version / metrics.SUMMARY_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "wrote %s (per_map n_eval=%s, series n_eval=%s, schema_version=%s)",
        path,
        summary["per_map"]["n_eval"],
        summary["series"]["n_eval"],
        summary["schema_version"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
