"""P30 forecast-log driver: freeze freshly exported predictions (D1/D7/D8).

Reads the just-written ``<output-dir>/<version>/predictions.json`` (the
P5 export's artifact), validates it against the wire contract, and
appends each upcoming fixture's frozen forecast to the append-only
``<output-dir>/<version>/forecast_log.jsonl``. This is a *separate*
driver run immediately after ``drivers.export_predictions`` in both
``scripts/pipeline.sh`` chains, so the export itself stays untouched and
keeps its "exit 0 always" contract (D1).

The write is append-only and verified (D6/D7): the existing log is read
and validated with :func:`presentation.forecast_log.read_log` first (any
malformed line raises, naming its 1-based line number — the driver never
repairs the log), and new entries are written to a temp file in the same
directory, fsynced, then ``os.replace``d onto the target with ``finally``
cleanup — mirroring ``drivers.export_predictions.write_artifact``. Each
line is ``json.dumps(entry, sort_keys=True, ensure_ascii=False)`` and
the file always ends with a newline.

No-ops (D8): a rerun with unchanged forecasts does not rewrite the file
(its mtime is unchanged), an off-season artifact with zero fixtures
creates no file at all, and a missing ``predictions.json`` exits 2
rather than raising (matching the ``select_half_life`` missing-input
convention).

Exit codes:

- ``0`` — success, including a no-op rerun and an off-season run.
- ``2`` — ``predictions.json`` is missing for the requested version.
- Any other failure (a corrupt log, an artifact that fails
  ``presentation.contract.validate_artifact``, a bad timestamp, an
  unreadable file) raises, so ``scripts/pipeline.sh`` stops at the first
  nonzero exit.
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

from presentation import contract, forecast_log
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The export's artifact filename and this driver's output filename. Both
# are literal here (rather than imported from
# drivers.export_predictions.ARTIFACT_FILENAME) so this driver's import
# surface stays presentation-only per D2.
PREDICTIONS_FILENAME = "predictions.json"
FORECAST_LOG_FILENAME = "forecast_log.jsonl"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the append_forecast_log.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]`` (argparse's standard behavior). Passed
            through explicitly so tests can exercise the flags without
            touching the process-wide ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with two attributes: ``version``
        (``str``, default ``"v1"``) and ``output_dir`` (``str``, default
        ``"data"``). Together they locate
        ``<output_dir>/<version>/predictions.json`` and
        ``<output_dir>/<version>/forecast_log.jsonl``.

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Append freshly exported fixture predictions to the "
            "append-only forecast log."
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
    return parser.parse_args(argv)


def write_log_atomic(
    path, existing_text: str, new_entries: list[dict]
) -> None:
    """Append serialized entries to the log atomically (D7).

    Serializes each new entry to one line with
    ``json.dumps(entry, sort_keys=True, ensure_ascii=False)``, appends
    the lines to ``existing_text`` (adding a missing trailing newline
    first, defensively), and writes the result to a temp file created in
    the same directory, flushed and fsynced, then ``os.replace``d onto
    the target. The temp file is removed in a ``finally`` if the replace
    never happened, so a failed run leaves the pre-existing log
    untouched and no stray temp file.

    Args:
        path: The destination forecast-log path; its parent directory is
            created if missing.
        existing_text: The exact current bytes of the log as text (the
            empty string when the file does not exist yet). Existing
            line contents and order are preserved verbatim.
        new_entries: The non-empty list of entry dicts to append.

    Returns:
        None.

    Raises:
        TypeError: If any entry is not JSON-serializable (propagated
            from :func:`json.dumps`).
        OSError: If the directory cannot be created, the temp file
            cannot be created/written, or ``os.replace`` fails.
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the forecast-log append end to end (D12).

    Locates and parses ``predictions.json`` (returning ``2`` with an
    ERROR when it is missing), validates the artifact against the wire
    contract before touching the log, reads and validates the existing
    log, selects the new entries, appends them atomically only when
    there is something new, and logs one INFO summary line.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` on success (including no-op and off-season), or ``2``
        when ``predictions.json`` is missing for the version.

    Raises:
        json.JSONDecodeError: If ``predictions.json`` is not valid JSON.
        jsonschema.exceptions.ValidationError: If the artifact fails
            :func:`presentation.contract.validate_artifact`.
        ValueError: If the existing log is malformed (from
            :func:`presentation.forecast_log.read_log`) or a timestamp is
            bad (from :func:`presentation.forecast_log.select_new_entries`).
        OSError / TypeError: If the log cannot be read or written
            (propagated from :func:`write_log_atomic` /
            :func:`presentation.forecast_log.read_log`).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    output_dir = Path(args.output_dir)
    predictions_path = output_dir / args.version / PREDICTIONS_FILENAME
    if not predictions_path.exists():
        logger.error(
            "predictions.json not found at %s; run `python -m "
            "drivers.export_predictions --version %s --output-dir %s` "
            "first",
            predictions_path,
            args.version,
            output_dir,
        )
        return 2

    artifact = json.loads(predictions_path.read_text(encoding="utf-8"))
    contract.validate_artifact(artifact)

    log_path = output_dir / args.version / FORECAST_LOG_FILENAME
    existing = forecast_log.read_log(log_path)
    new_entries, counts = forecast_log.select_new_entries(artifact, existing)

    if new_entries:
        existing_text = ""
        if log_path.exists():
            existing_text = log_path.read_text(encoding="utf-8")
        write_log_atomic(log_path, existing_text, new_entries)

    logger.info(
        "forecast log %s: appended %d, unchanged %d, "
        "skipped_started %d, total_entries %d",
        log_path,
        counts["appended"],
        counts["unchanged"],
        counts["skipped_started"],
        len(existing) + len(new_entries),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
