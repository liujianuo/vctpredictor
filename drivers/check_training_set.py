"""P31 daily-retrain gate: decide whether the training set changed (D2/D3).

Compares the materialised ``matches.parquet`` match ids against the
tracked sidecar ``<output_dir>/<version>/training_set.json``, which is a
snapshot of the sorted match-id list the fitted models were trained on
(the *training set identity*; the trainers' own M10 train split is
unchanged). The daily pipeline calls this before retraining, and calls
``stamp`` again after a successful promotion to record the new identity.

Three subcommands:

- ``check`` — compare the current table with the sidecar.
  - Exit **0**: retrain needed — the sidecar is missing, or the current
    table has ids the sidecar does not (unless a sticky rejection
    record matches, see below).
  - Exit **10**: up to date — the current set is a subset of the
    sidecar (an id that disappeared from the table is logged as a
    WARNING, never a retrain trigger), or the current set is unchanged
    since the last rejected promotion.
  - Exit **2**: ``matches.parquet`` is missing for the version.
  - A malformed sidecar or rejection record raises (``ValueError``), so
    the process exits 1.
- ``stamp`` — write ``training_set.json`` atomically from the current
  table and remove any obsolete ``promotion_rejected.json``. Exit 0.
- ``reject`` — write ``promotion_rejected.json`` atomically from the
  current table (the sticky rejection record). Exit 0, or 2 when
  ``matches.parquet`` is missing.

The sidecar shape (keys sorted, D2): ``match_ids`` (sorted list of str),
``n_matches`` (int), ``sha256`` (hex of ``json.dumps(match_ids,
separators=(",", ":"))``), ``stamped_at`` (naive UTC ISO seconds). The
rejection record shape (D3): ``match_ids_sha256`` (the same hash),
``n_matches``, ``rejected_at`` (naive UTC ISO seconds) and ``reasons``
(list of str).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from drivers import evaluate
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The sidecar filename under <output-dir>/<version>/.
TRAINING_SET_FILENAME = "training_set.json"

# The sticky rejection-record filename (D3).
PROMOTION_REJECTED_FILENAME = "promotion_rejected.json"

# The exact sidecar key set (D2). ``read_sidecar`` rejects any deviation.
SIDECAR_KEYS = frozenset({"match_ids", "n_matches", "sha256", "stamped_at"})

# The exact rejection-record key set (D3).
REJECTION_KEYS = frozenset(
    {"match_ids_sha256", "n_matches", "rejected_at", "reasons"}
)


def current_match_ids(matches_df: pd.DataFrame) -> list[str]:
    """Return the sorted, deduplicated string match ids of a matches table.

    Reads the raw ``match_id`` column (never identity-rekeyed values) and
    returns them sorted as strings, with duplicates removed — the stable
    training-set identity the sidecar and the comparison both use (D1).

    Args:
        matches_df: The materialised ``matches`` DataFrame (needs a
            ``match_id`` column).

    Returns:
        A sorted list of unique string match ids.

    Raises:
        KeyError: If ``matches_df`` lacks ``match_id`` (propagated from
            pandas column access).
    """
    return sorted({str(match_id) for match_id in matches_df["match_id"]})


def match_ids_sha256(match_ids) -> str:
    """Return the canonical SHA-256 of a match-id list (D2/D3).

    Hashes ``json.dumps(list(match_ids), separators=(",", ":"))`` so two
    lists with the same ids in the same order hash identically; this is
    the shared identity used by both ``training_set.json`` and
    ``promotion_rejected.json``.

    Args:
        match_ids: The sorted list of string match ids.

    Returns:
        The lowercase hexadecimal SHA-256 digest string.

    Raises:
        TypeError: If ``match_ids`` is not JSON-serializable.
    """
    return hashlib.sha256(
        json.dumps(list(match_ids), separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_sidecar(match_ids: list[str], stamped_at: str) -> dict:
    """Build the training-set sidecar dict for a sorted match-id list (D2).

    The ``sha256`` is over the compact canonical JSON of the sorted
    ``match_ids`` list, so two sidecars with the same ids hash the same
    regardless of the file's own formatting.

    Args:
        match_ids: The sorted list of string match ids (the training set
            identity).
        stamped_at: The naive UTC ISO-seconds stamp string.

    Returns:
        A dict with the four sorted keys ``match_ids``, ``n_matches``,
        ``sha256`` and ``stamped_at``.

    Raises:
        TypeError: If ``match_ids`` is not JSON-serializable (propagated
            from :func:`json.dumps`).
    """
    match_ids = list(match_ids)
    return {
        "match_ids": match_ids,
        "n_matches": len(match_ids),
        "sha256": match_ids_sha256(match_ids),
        "stamped_at": stamped_at,
    }


def read_sidecar(path) -> dict | None:
    """Read and strictly validate a training-set sidecar (D3).

    Returns ``None`` when the sidecar does not exist (the first-run
    state). Otherwise parses it as JSON and enforces exactly the
    :data:`SIDECAR_KEYS` keys, a ``match_ids`` list of strings, an
    ``n_matches`` equal to its length, and a ``sha256`` matching the
    recomputed value — any violation raises ``ValueError`` (a malformed
    sidecar is a bug, never silently repaired).

    Args:
        path: The sidecar file path (path-like).

    Returns:
        The parsed sidecar dict, or ``None`` when the file does not
        exist.

    Raises:
        ValueError: If the sidecar has an unexpected key set, a
            non-list/non-string ``match_ids``, an ``n_matches`` mismatch,
            or a ``sha256`` mismatch.
        json.JSONDecodeError: If the sidecar is not valid JSON
            (propagated from :func:`json.loads`).
        OSError: If the file exists but cannot be read.
        UnicodeDecodeError: If the file is not valid UTF-8.
    """
    path = Path(path)
    if not path.exists():
        return None
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(sidecar, dict) or set(sidecar.keys()) != SIDECAR_KEYS:
        keys_desc = (
            sorted(sidecar) if isinstance(sidecar, dict)
            else type(sidecar).__name__
        )
        raise ValueError(
            f"training set sidecar {path} has keys {keys_desc}; "
            f"expected exactly {sorted(SIDECAR_KEYS)}"
        )
    match_ids = sidecar["match_ids"]
    if not isinstance(match_ids, list) or not all(
        isinstance(match_id, str) for match_id in match_ids
    ):
        raise ValueError(
            f"training set sidecar {path} match_ids is not a list of "
            "strings"
        )
    if sidecar["n_matches"] != len(match_ids):
        raise ValueError(
            f"training set sidecar {path} n_matches={sidecar['n_matches']} "
            f"does not match len(match_ids)={len(match_ids)}"
        )
    expected_sha = match_ids_sha256(match_ids)
    if sidecar["sha256"] != expected_sha:
        raise ValueError(
            f"training set sidecar {path} sha256={sidecar['sha256']!r} "
            f"does not match recomputed {expected_sha!r}"
        )
    return sidecar


def build_rejection(
    match_ids: list[str], rejected_at: str, reasons: list[str]
) -> dict:
    """Build the sticky rejection record for a match-id list (D3).

    The record identifies the rejected match set by the same
    :func:`match_ids_sha256` hash the sidecar uses, so :func:`_check`
    can compare the current set against a past rejection without
    storing the ids twice.

    Args:
        match_ids: The sorted list of string match ids.
        rejected_at: The naive UTC ISO-seconds stamp string.
        reasons: The promotion-gate rejection reasons (may be empty).

    Returns:
        A dict with exactly the :data:`REJECTION_KEYS` keys.

    Raises:
        TypeError: If ``match_ids`` is not JSON-serializable.
    """
    match_ids = list(match_ids)
    return {
        "match_ids_sha256": match_ids_sha256(match_ids),
        "n_matches": len(match_ids),
        "rejected_at": rejected_at,
        "reasons": list(reasons),
    }


def read_rejection(path) -> dict | None:
    """Read and strictly validate a sticky rejection record (D3).

    Returns ``None`` when the record does not exist. Otherwise parses it
    as JSON and enforces exactly the :data:`REJECTION_KEYS` keys with the
    expected value types (a string hash, a non-negative integer count, a
    string timestamp, and a list of strings) — any violation raises
    ``ValueError``, never silently repairing a malformed record.

    Args:
        path: The rejection-record file path (path-like).

    Returns:
        The parsed record dict, or ``None`` when the file does not exist.

    Raises:
        ValueError: If the record has an unexpected key set or a
            wrong-typed field.
        json.JSONDecodeError: If the record is not valid JSON.
        OSError: If the file exists but cannot be read.
        UnicodeDecodeError: If the file is not valid UTF-8.
    """
    path = Path(path)
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or set(record.keys()) != REJECTION_KEYS:
        keys_desc = (
            sorted(record) if isinstance(record, dict)
            else type(record).__name__
        )
        raise ValueError(
            f"promotion rejected record {path} has keys {keys_desc}; "
            f"expected exactly {sorted(REJECTION_KEYS)}"
        )
    bad_types = (
        not isinstance(record["match_ids_sha256"], str)
        or not isinstance(record["n_matches"], int)
        or record["n_matches"] < 0
        or not isinstance(record["rejected_at"], str)
        or not isinstance(record["reasons"], list)
        or not all(isinstance(reason, str) for reason in record["reasons"])
    )
    if bad_types:
        raise ValueError(
            f"promotion rejected record {path} has a wrong-typed field; "
            "expected {match_ids_sha256: str, n_matches: int, "
            "rejected_at: str, reasons: list[str]}"
        )
    return record


def new_match_ids(current: list[str], sidecar: dict) -> list[str]:
    """Return the current ids absent from the sidecar (the new matches).

    ``current`` is already sorted, so the returned list is sorted too. An
    id that is in the sidecar but not current (a disappeared match) is
    deliberately *not* reported here — that is the caller's WARNING case,
    not a retrain trigger (D3).

    Args:
        current: The sorted list of current match ids.
        sidecar: The parsed sidecar dict (needs ``match_ids``).

    Returns:
        The sorted list of match ids in ``current`` but not in the
        sidecar.

    Raises:
        Nothing.
    """
    trained = set(sidecar["match_ids"])
    return [match_id for match_id in current if match_id not in trained]


def write_sidecar_atomic(path, sidecar: dict) -> None:
    """Write the sidecar atomically (D3).

    Serializes with ``json.dumps(sidecar, indent=2, sort_keys=True)``,
    writes to a temp file in the same directory, fsyncs, and
    ``os.replace``s onto the target with ``finally`` cleanup — the same
    pattern as :func:`drivers.append_forecast_log.write_log_atomic`.

    Args:
        path: The destination sidecar path; its parent directory is
            created if missing.
        sidecar: The sidecar dict to write.

    Returns:
        None.

    Raises:
        TypeError: If the sidecar is not JSON-serializable.
        OSError: If the directory/temp file cannot be created or the
            ``os.replace`` fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(sidecar, indent=2, sort_keys=True) + "\n"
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
    """Parse the check_training_set.py command line.

    Three subcommands — ``check``, ``stamp`` and ``reject`` — each taking
    ``--version`` (default ``"v1"``) and ``--output-dir`` (default
    ``"data"``); ``check`` also takes ``--ignore-rejected``.

    Args:
        argv: The argument list to parse; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``subcommand``, ``version``,
        ``output_dir`` and (for ``check`` only) ``ignore_rejected``
        (``bool``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compare, stamp or reject the training-set identity for the "
            "daily retrain gate."
        )
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    check_parser = subparsers.add_parser(
        "check", help="compare matches.parquet with training_set.json"
    )
    check_parser.add_argument(
        "--version",
        default="v1",
        help="input/output subdirectory name under --output-dir (default: v1)",
    )
    check_parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "parent directory the version subdirectory lives under "
            "(default: data)"
        ),
    )
    check_parser.add_argument(
        "--ignore-rejected",
        action="store_true",
        help="skip the sticky-rejection skip rule and always retrain",
    )

    for name, help_text in (
        ("stamp", "write training_set.json from matches.parquet"),
        ("reject", "write promotion_rejected.json from matches.parquet"),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument(
            "--version",
            default="v1",
            help="input/output subdirectory name under --output-dir "
            "(default: v1)",
        )
        sub.add_argument(
            "--output-dir",
            default=str(DEFAULT_OUTPUT_DIR),
            help=(
                "parent directory the version subdirectory lives under "
                "(default: data)"
            ),
        )
    return parser.parse_args(argv)


def _naive_utc_now_iso() -> str:
    """Return the current time as a naive UTC ISO-seconds string.

    Matches the export's D8 timestamp policy: timezone-naive UTC with
    second precision (``timezone.utc`` keeps Python 3.10 parity).

    Returns:
        The current naive UTC time as ``YYYY-MM-DDTHH:MM:SS``.

    Raises:
        Nothing.
    """
    now = datetime.now(timezone.utc).replace(  # noqa: UP017
        tzinfo=None, microsecond=0
    )
    return now.isoformat(timespec="seconds")


def _check(args) -> int:
    """Implement the ``check`` subcommand (D3).

    Compares the current ``matches.parquet`` ids with the sidecar and,
    when a retrain would otherwise be needed, the sticky rejection
    record. Returns the daily-gate exit code: 0 (retrain), 10 (up to
    date, or unchanged since the last rejection) or 2 (missing matches
    table). ``--ignore-rejected`` bypasses the rejection skip.

    Args:
        args: The parsed ``argparse.Namespace`` (needs ``version``,
            ``output_dir`` and ``ignore_rejected``).

    Returns:
        ``0``, ``10`` or ``2`` per the module docstring.

    Raises:
        ValueError: If the sidecar or rejection record is malformed
            (from :func:`read_sidecar` / :func:`read_rejection`).
        FileNotFoundError: If ``matches.parquet`` cannot be read for a
            reason other than absence (propagated from
            :func:`drivers.evaluate.load_matches_table`).
    """
    output_dir = Path(args.output_dir)
    matches_path = output_dir / args.version / "matches.parquet"
    if not matches_path.exists():
        logger.error(
            "matches.parquet not found at %s; run `python -m "
            "drivers.materialize --version %s --output-dir %s` first",
            matches_path,
            args.version,
            output_dir,
        )
        return 2

    matches_df = evaluate.load_matches_table(output_dir, args.version)
    current = current_match_ids(matches_df)
    sidecar_path = output_dir / args.version / TRAINING_SET_FILENAME
    sidecar = read_sidecar(sidecar_path)

    if sidecar is None:
        logger.info(
            "training_set.json missing; retrain needed: n_new=%d "
            "n_current=%d n_trained=0",
            len(current),
            len(current),
        )
        retrain_needed = True
    else:
        disappeared = sorted(set(sidecar["match_ids"]) - set(current))
        if disappeared:
            logger.warning(
                "%d match id(s) present in training_set.json disappeared "
                "from matches.parquet (not a retrain trigger): %s",
                len(disappeared),
                disappeared,
            )

        new = new_match_ids(current, sidecar)
        if new:
            logger.info(
                "new completed matches; retrain needed: n_new=%d "
                "n_current=%d n_trained=%d",
                len(new),
                len(current),
                len(sidecar["match_ids"]),
            )
        retrain_needed = bool(new)

    if retrain_needed and not args.ignore_rejected:
        rejection_path = (
            output_dir / args.version / PROMOTION_REJECTED_FILENAME
        )
        rejection = read_rejection(rejection_path)
        if (
            rejection is not None
            and rejection["match_ids_sha256"] == match_ids_sha256(current)
        ):
            logger.info(
                "match set unchanged since rejection at %s; skipping "
                "retrain",
                rejection["rejected_at"],
            )
            return 10

    if retrain_needed:
        return 0
    logger.info(
        "training set up to date: n_new=0 n_current=%d n_trained=%d",
        len(current),
        len(sidecar["match_ids"]),
    )
    return 10


def _stamp(args) -> int:
    """Implement the ``stamp`` subcommand (D3).

    Reads the current ``matches.parquet``, builds the sidecar and writes
    it atomically. Re-stamping is deterministic apart from
    ``stamped_at``.

    Args:
        args: The parsed ``argparse.Namespace`` (needs ``version`` and
            ``output_dir``).

    Returns:
        ``0`` on success.

    Raises:
        FileNotFoundError: If ``matches.parquet`` is missing (propagated
            from :func:`drivers.evaluate.load_matches_table`).
        OSError / TypeError: If the sidecar cannot be written (propagated
            from :func:`write_sidecar_atomic`).
    """
    output_dir = Path(args.output_dir)
    matches_df = evaluate.load_matches_table(output_dir, args.version)
    match_ids = current_match_ids(matches_df)
    sidecar = build_sidecar(match_ids, _naive_utc_now_iso())
    sidecar_path = output_dir / args.version / TRAINING_SET_FILENAME
    write_sidecar_atomic(sidecar_path, sidecar)
    rejection_path = output_dir / args.version / PROMOTION_REJECTED_FILENAME
    if rejection_path.exists():
        rejection_path.unlink()
        logger.info("removed obsolete promotion_rejected.json")
    logger.info(
        "training set stamped: n_matches=%d -> %s",
        len(match_ids),
        sidecar_path,
    )
    return 0


def _reject(args) -> int:
    """Implement the ``reject`` subcommand (D3).

    Writes the sticky ``promotion_rejected.json`` record from the current
    ``matches.parquet`` ids, copying the ``reasons`` from
    ``promotion_report.json`` when it exists (an empty list otherwise).

    Args:
        args: The parsed ``argparse.Namespace`` (needs ``version`` and
            ``output_dir``).

    Returns:
        ``0`` on success, or ``2`` when ``matches.parquet`` is missing.

    Raises:
        FileNotFoundError: If ``matches.parquet`` is missing for a reason
            other than absence (propagated from
            :func:`drivers.evaluate.load_matches_table`).
        OSError / TypeError: If the record cannot be written (propagated
            from :func:`write_sidecar_atomic`).
    """
    output_dir = Path(args.output_dir)
    matches_path = output_dir / args.version / "matches.parquet"
    if not matches_path.exists():
        logger.error(
            "matches.parquet not found at %s; run `python -m "
            "drivers.materialize --version %s --output-dir %s` first",
            matches_path,
            args.version,
            output_dir,
        )
        return 2

    matches_df = evaluate.load_matches_table(output_dir, args.version)
    match_ids = current_match_ids(matches_df)
    report_path = output_dir / args.version / "promotion_report.json"
    reasons: list[str] = []
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            reasons = list(report.get("reasons", []))
        except (json.JSONDecodeError, OSError):
            reasons = []
    record = build_rejection(match_ids, _naive_utc_now_iso(), reasons)
    rejection_path = output_dir / args.version / PROMOTION_REJECTED_FILENAME
    write_sidecar_atomic(rejection_path, record)
    logger.info(
        "promotion rejection recorded: n_matches=%d -> %s",
        len(match_ids),
        rejection_path,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check_training_set driver end to end.

    Parses the subcommand and dispatches to :func:`_check` /
    :func:`_stamp` / :func:`_reject`.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0``, ``10`` or ``2`` for ``check``; ``0`` for ``stamp`` and
        ``reject`` (see the module docstring).

    Raises:
        ValueError / json.JSONDecodeError / OSError / FileNotFoundError:
            Propagated from the subcommand implementations.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.subcommand == "check":
        return _check(args)
    if args.subcommand == "stamp":
        return _stamp(args)
    return _reject(args)


if __name__ == "__main__":
    sys.exit(main())
