"""Fetch team logos, extract brand colours and update branding data (P39a).

Collects the team ids the site shows (upcoming fixtures, the results
archive and the previous export), fetches each missing team's vlr.gg
team page (name, tag, logo URL), downloads and normalises the logo to a
64x64 PNG under ``web/public/logos/<team_id>.png``, extracts
primary/secondary colours via :func:`utils.color.extract_brand_colors`,
and writes ``<output-dir>/<site-version>/team_branding.json``
atomically. The artifact is cumulative: teams already recorded but no
longer shown are kept.

The driver is fail-soft and polite. robots.txt is fetched once per run
(only when at least one team needs fetching), every team page is
checked with :func:`scraper.vlr.assert_allowed`, team pages are fetched
uncached, a configurable delay is slept before every HTTP request
except the first, at most ``--max-teams`` teams are fetched per run,
and per-team failures are recorded as ``failed`` while the run
continues. Logo images are only fetched from an allowlist of HTTPS
hosts (:data:`ALLOWED_LOGO_HOSTS`), with redirects disabled and a
streamed :data:`MAX_IMAGE_BYTES` cap. A blocked response (HTTP 403/429
or repeated 5xx) stops the run immediately with whatever progress has
been made recorded.

Exit codes:

- ``0`` — success, including per-team failures, a robots.txt fetch
  failure (network work skipped, WARNING logged), offline runs and
  runs with nothing to do.
- ``2`` — usage/config error: argparse errors (unknown flag, negative
  ``--max-teams``/``--delay``/``--retry-after-days``) or an existing
  artifact that is not valid JSON / lacks ``schema_version == 1`` / has
  no ``teams`` object. The existing file is left untouched and no
  network request is made.
- ``5`` — vlr.gg or the image CDN blocked or rate-limited a request
  (403/429 or repeated 5xx). The run stops immediately, no further
  requests are made, the artifact is written with the progress so far
  (the blocked team is not recorded), and the run must **not** be
  retried automatically.

Offline mode (``--offline``) makes no network requests at all: it only
validates/loads the artifact, optionally re-extracts colours
(``--reextract``) from the committed PNGs, and writes the artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from PIL import Image, UnidentifiedImageError

from scraper import teams as scraper_teams
from scraper import vlr
from utils import color

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = "data"
DEFAULT_VERSION = "world"
DEFAULT_SITE_VERSION = "v1"
DEFAULT_LOGO_DIR = REPO_ROOT / "web" / "public" / "logos"
ARTIFACT_FILENAME = "team_branding.json"
SCHEMA_VERSION = 1
MAX_IMAGE_BYTES = 1024 * 1024
LOGO_SIZE = 64
MAX_ERROR_LENGTH = 120
_TEAM_ID_RE = re.compile(r"^[0-9]+$")
# Only these hosts (over https) may be fetched as a logo image: VLR's
# image CDN and vlr.gg itself. A page-controlled src pointing anywhere
# else is rejected before any request is made.
ALLOWED_LOGO_HOSTS = frozenset({"owcdn.net", "vlr.gg", "www.vlr.gg"})

# Reject decompression bombs; Pillow is only imported by this driver.
Image.MAX_IMAGE_PIXELS = 16_000_000


class _ImageError(Exception):
    """A logo image failed download validation or Pillow decoding.

    Raised internally by the image validation/normalisation helpers so
    the per-team failure path can format a short ``image: ...``
    ``last_error`` value. Never escapes :func:`run_branding`.
    """


def _resolve_path(path: str | Path) -> Path:
    """Resolve a CLI path against the repository root.

    Args:
        path: An absolute path, or a path relative to the repository
            root.

    Returns:
        The resolved :class:`pathlib.Path`.

    Raises:
        Nothing.
    """
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def _utc_now() -> datetime:
    """Return the current naive UTC datetime with second precision.

    Returns:
        ``datetime.now`` in UTC with ``tzinfo`` stripped and
        microseconds zeroed, matching the artifact timestamp format.

    Raises:
        Nothing.
    """
    return datetime.now(timezone.utc).replace(  # noqa: UP017
        tzinfo=None, microsecond=0
    )


def _naive_utc(value: datetime) -> datetime:
    """Convert a datetime to naive UTC with second precision.

    Args:
        value: A naive or timezone-aware datetime.

    Returns:
        The equivalent naive UTC datetime with microseconds zeroed.

    Raises:
        Nothing.
    """
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(  # noqa: UP017
            tzinfo=None
        )
    return value.replace(microsecond=0)


def _format_timestamp(value: datetime) -> str:
    """Format a naive UTC datetime as the artifact timestamp string.

    Args:
        value: The datetime to format.

    Returns:
        A ``YYYY-MM-DDTHH:MM:SS`` string.

    Raises:
        Nothing.
    """
    return _naive_utc(value).isoformat(timespec="seconds")


def _parse_timestamp(value: object) -> datetime | None:
    """Parse an artifact timestamp string into a naive UTC datetime.

    Args:
        value: The stored ``last_attempt_at`` value; expected to be an
            ISO-8601 string.

    Returns:
        The parsed naive UTC datetime, or ``None`` when the value is
        missing, not a string or not parseable.

    Raises:
        Nothing.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(  # noqa: UP017
            tzinfo=None
        )
    return parsed.replace(microsecond=0)


def _parse_now_arg(value: str) -> datetime:
    """Parse a ``--now`` ISO timestamp into a naive UTC datetime.

    Args:
        value: The raw command-line value, e.g.
            ``"2026-12-20T00:00:00"`` or with a trailing ``Z``.

    Returns:
        The parsed naive UTC datetime with second precision.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a valid
            ISO-8601 datetime.
    """
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --now value {value!r}: expected ISO datetime"
        ) from exc
    return _naive_utc(parsed)


def _non_negative_int(value: str) -> int:
    """Parse a non-negative integer command-line argument.

    Args:
        value: The raw command-line value.

    Returns:
        The parsed integer, which is >= 0.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not an integer or
            is negative.
    """
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected an integer, got {value!r}"
        ) from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"value must be >= 0, got {parsed}"
        )
    return parsed


def _non_negative_float(value: str) -> float:
    """Parse a non-negative float command-line argument.

    Args:
        value: The raw command-line value.

    Returns:
        The parsed float, which is >= 0.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a float or is
            negative or NaN.
    """
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a number, got {value!r}"
        ) from exc
    if parsed < 0 or math.isnan(parsed):
        raise argparse.ArgumentTypeError(
            f"value must be >= 0, got {value!r}"
        )
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the fetch_team_branding.py command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with attributes ``version`` (str,
        default ``"world"``), ``site_version`` (str, default ``"v1"``),
        ``output_dir`` (str, default ``"data"``), ``logo_dir`` (str,
        default ``<repo>/web/public/logos``), ``max_teams`` (int, >= 0,
        default 60), ``retry_after_days`` (float, >= 0, default 7.0),
        ``delay`` (float, >= 0, default 2.0), ``offline`` (bool),
        ``reextract`` (bool) and ``now`` (datetime or ``None``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior,
            exit code 2).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Fetch team logos and colours from vlr.gg team pages and "
            "update the committed team branding artifact."
        )
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help=(
            "dataset version used to locate upcoming_fixtures.json "
            f"(default: {DEFAULT_VERSION})"
        ),
    )
    parser.add_argument(
        "--site-version",
        default=DEFAULT_SITE_VERSION,
        help=(
            "site directory holding the branding artifact, results "
            f"archive and previous export (default: {DEFAULT_SITE_VERSION})"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "parent directory of the dataset/site subdirectories "
            f"(default: {DEFAULT_OUTPUT_DIR})"
        ),
    )
    parser.add_argument(
        "--logo-dir",
        default=str(DEFAULT_LOGO_DIR),
        help=(
            "directory the normalised 64x64 PNG logos are written to "
            f"(default: {DEFAULT_LOGO_DIR})"
        ),
    )
    parser.add_argument(
        "--max-teams",
        type=_non_negative_int,
        default=60,
        help="maximum number of teams to fetch this run (default: 60)",
    )
    parser.add_argument(
        "--retry-after-days",
        type=_non_negative_float,
        default=7.0,
        help=(
            "days before a failed/no-logo team is retried "
            "(default: 7)"
        ),
    )
    parser.add_argument(
        "--delay",
        type=_non_negative_float,
        default=2.0,
        help=(
            "seconds to sleep before every HTTP request except the "
            "first (default: 2.0)"
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "make no network requests at all: only load/validate, "
            "optionally re-extract colours, and write the artifact"
        ),
    )
    parser.add_argument(
        "--reextract",
        action="store_true",
        help=(
            "recompute primary/secondary/chromatic_fraction for every "
            "ok team from its committed PNG (no network needed)"
        ),
    )
    parser.add_argument(
        "--now",
        type=_parse_now_arg,
        default=None,
        help=(
            "test hook: override the current UTC time with an ISO "
            "datetime"
        ),
    )
    return parser.parse_args(argv)


def _load_existing_artifact(
    path: Path,
) -> tuple[dict[str, dict] | None, str | None]:
    """Load and validate an existing branding artifact.

    Args:
        path: The artifact path.

    Returns:
        A ``(teams, error)`` tuple. When the file does not exist the
        result is ``({}, None)``. When valid, ``teams`` is the loaded
        ``teams`` mapping and ``error`` is ``None``. When invalid,
        ``teams`` is ``None`` and ``error`` describes the problem. A
        team key that is not a string of ASCII digits
        (``^[0-9]+$``) makes the artifact invalid, so no path is ever
        built from an unvalidated key.

    Raises:
        Nothing; read/parse errors are reported in ``error``.
    """
    if not path.exists():
        return {}, None
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"{path} is not valid JSON ({exc})"
    if not isinstance(data, dict):
        return None, f"{path} top-level value is not an object"
    if data.get("schema_version") != SCHEMA_VERSION:
        return None, (
            f"{path} schema_version is not {SCHEMA_VERSION}"
        )
    teams = data.get("teams")
    if not isinstance(teams, dict):
        return None, f"{path} has no teams object"
    for team_id, entry in teams.items():
        if (
            not isinstance(team_id, str)
            or _TEAM_ID_RE.fullmatch(team_id) is None
            or not isinstance(entry, dict)
        ):
            return None, (
                f"{path} teams must map digit ids to objects"
            )
    return teams, None


def _read_json_source(path: Path) -> object | None:
    """Read an optional JSON source file, logging and skipping errors.

    Args:
        path: The source file path.

    Returns:
        The parsed JSON value, or ``None`` when the file is missing or
        cannot be read/parsed (a missing file is logged at INFO, an
        unparseable one at WARNING).

    Raises:
        Nothing; every expected read/parse failure is logged and
        treated as an absent source.
    """
    if not path.exists():
        logger.info("source %s is missing; skipped", path)
        return None
    try:
        raw = path.read_text(encoding="utf-8")
        return json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning(
            "source %s could not be parsed (%s); skipped", path, exc
        )
        return None


def _valid_team_id(value: object) -> str | None:
    """Normalise a source team id, keeping only digit strings.

    Args:
        value: A team id value read from a fixtures/results source.

    Returns:
        The id as a string of ASCII digits, or ``None`` for placeholder
        values (``"TBD"``, empty, ``None``) and anything not matching
        ``^[0-9]+$``.

    Raises:
        Nothing.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        value = str(value)
    if not isinstance(value, str):
        return None
    if _TEAM_ID_RE.fullmatch(value) is None:
        return None
    return value


def _ids_from_fixtures_file(path: Path) -> list[str]:
    """Collect team ids from an upcoming_fixtures.json file.

    Args:
        path: Path to ``upcoming_fixtures.json``.

    Returns:
        Valid team ids encountered in ``fixtures[*]`` (``team_a_id``
        then ``team_b_id``), in file order, including duplicates.

    Raises:
        Nothing; malformed sources are logged and skipped.
    """
    data = _read_json_source(path)
    if data is None:
        return []
    if not isinstance(data, dict) or not isinstance(
        data.get("fixtures"), list
    ):
        logger.warning(
            "source %s has no fixtures list; skipped", path
        )
        return []
    ids: list[str] = []
    for fixture in data["fixtures"]:
        if not isinstance(fixture, dict):
            continue
        for key in ("team_a_id", "team_b_id"):
            team_id = _valid_team_id(fixture.get(key))
            if team_id is not None:
                ids.append(team_id)
    return ids


def _ids_from_results_archive(path: Path) -> list[str]:
    """Collect team ids from a results_archive.json file.

    Args:
        path: Path to ``results_archive.json``.

    Returns:
        Valid team ids encountered in ``matches[*]`` (``team1_id`` then
        ``team2_id``), in file order, including duplicates.

    Raises:
        Nothing; malformed sources are logged and skipped.
    """
    data = _read_json_source(path)
    if data is None:
        return []
    if not isinstance(data, dict) or not isinstance(
        data.get("matches"), list
    ):
        logger.warning(
            "source %s has no matches list; skipped", path
        )
        return []
    ids: list[str] = []
    for match in data["matches"]:
        if not isinstance(match, dict):
            continue
        for key in ("team1_id", "team2_id"):
            team_id = _valid_team_id(match.get(key))
            if team_id is not None:
                ids.append(team_id)
    return ids


def _ids_from_predictions(path: Path) -> list[str]:
    """Collect team ids from a previous predictions.json export.

    Args:
        path: Path to ``predictions.json``.

    Returns:
        Valid team ids encountered in ``fixtures[*]`` and then
        ``results[*]`` (``team_a.id`` then ``team_b.id``), in file
        order, including duplicates.

    Raises:
        Nothing; malformed sources are logged and skipped.
    """
    data = _read_json_source(path)
    if data is None:
        return []
    if not isinstance(data, dict):
        logger.warning(
            "source %s top-level value is not an object; skipped", path
        )
        return []
    ids: list[str] = []
    for key in ("fixtures", "results"):
        records = data.get(key)
        if records is None:
            continue
        if not isinstance(records, list):
            logger.warning(
                "source %s %s is not a list; skipped", path, key
            )
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            for side in ("team_a", "team_b"):
                team = record.get(side)
                if not isinstance(team, dict):
                    continue
                team_id = _valid_team_id(team.get("id"))
                if team_id is not None:
                    ids.append(team_id)
    return ids


def _collect_team_ids(
    output_dir: Path, version: str, site_version: str
) -> list[str]:
    """Collect the site's team ids from the three priority sources.

    Priority order is (1) ``upcoming_fixtures.json``, (2)
    ``results_archive.json`` and (3) the previous ``predictions.json``.
    Within each priority group ids are sorted by ascending integer id;
    duplicates keep their first (highest-priority) position.

    Args:
        output_dir: The resolved output directory containing the
            dataset and site subdirectories.
        version: The dataset version subdirectory for
            ``upcoming_fixtures.json``.
        site_version: The site version subdirectory for
            ``results_archive.json`` and ``predictions.json``.

    Returns:
        The ordered, de-duplicated list of digit-only team id strings.

    Raises:
        Nothing; missing or malformed sources are skipped.
    """
    groups = [
        _ids_from_fixtures_file(
            output_dir / version / "upcoming_fixtures.json"
        ),
        _ids_from_results_archive(
            output_dir / site_version / "results_archive.json"
        ),
        _ids_from_predictions(
            output_dir / site_version / "predictions.json"
        ),
    ]
    ordered: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for team_id in sorted(
            set(group), key=lambda value: (int(value), value)
        ):
            if team_id in seen:
                continue
            seen.add(team_id)
            ordered.append(team_id)
    return ordered


def _attempts_of(entry: object) -> int:
    """Return the previous attempt count stored for a team.

    Args:
        entry: The existing artifact entry, or ``None`` when the team
            has no entry.

    Returns:
        The stored ``attempts`` integer when it is a non-negative
        integer, else ``0``.

    Raises:
        Nothing.
    """
    if not isinstance(entry, dict):
        return 0
    attempts = entry.get("attempts", 0)
    if isinstance(attempts, bool) or not isinstance(attempts, int):
        return 0
    return max(0, attempts)


def _needs_fetch(
    team_id: str,
    entry: object,
    now_dt: datetime,
    retry_after_days: float,
    logo_dir: Path,
) -> bool:
    """Decide whether a team needs fetching on this run (D6).

    Args:
        team_id: The team id being considered.
        entry: The existing artifact entry, or ``None`` when absent.
        now_dt: The run's naive UTC reference time.
        retry_after_days: The minimum days before a failed/no_logo
            team is retried.
        logo_dir: The directory holding ``<team_id>.png`` logos.

    Returns:
        ``True`` when the team has no entry, its status is ``failed``
        or ``no_logo`` and its last attempt is at least
        ``retry_after_days`` ago (or unparseable/missing), its status
        is unknown, or its status is ``ok`` but its PNG is missing on
        disk; otherwise ``False``.

    Raises:
        Nothing.
    """
    if not isinstance(entry, dict):
        return True
    status = entry.get("status")
    if status == "ok":
        return not (logo_dir / f"{team_id}.png").is_file()
    if status in ("failed", "no_logo"):
        last = _parse_timestamp(entry.get("last_attempt_at"))
        if last is None:
            return True
        return now_dt - last >= timedelta(days=retry_after_days)
    return True


def _format_error(stage: str, exc: BaseException) -> str:
    """Format a short per-team ``last_error`` string.

    Args:
        stage: The failure stage label, e.g. ``"fetch"``,
            ``"parse"`` or ``"image"``.
        exc: The caught exception.

    Returns:
        A single-line ``"<stage>: <detail>"`` string truncated to
        :data:`MAX_ERROR_LENGTH` characters.

    Raises:
        Nothing.
    """
    text = str(exc).strip()
    if text:
        text = text.splitlines()[0]
    else:
        text = type(exc).__name__
    return f"{stage}: {text}"[:MAX_ERROR_LENGTH]


def _atomic_write_if_changed(path: Path, data: bytes) -> bool:
    """Atomically write bytes to ``path`` unless it already has them.

    Writes to a temporary file in the destination directory, fsyncs it
    and ``os.replace``-s it onto the target. If ``path`` already exists
    with byte-identical content, nothing is written (leaving its mtime
    unchanged).

    Args:
        path: The destination file path; missing parent directories
            are created.
        data: The exact bytes to write.

    Returns:
        ``True`` when the file was written (or replaced), ``False``
        when the existing content was already identical.

    Raises:
        OSError: If reading the existing file, creating directories or
            temp files, writing, fsyncing or replacing fails.
    """
    try:
        if path.read_bytes() == data:
            return False
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = None
    tmp_path: str | None = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        with os.fdopen(fd, "wb") as handle:
            fd = None
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
        return True
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass


def _normalise_logo(
    data: bytes,
) -> tuple[bytes, list[tuple[int, int, int, int]]]:
    """Normalise image bytes to a 64x64 RGBA PNG and return its pixels.

    Opens the first frame from ``data``, converts to RGBA, thumbnails it
    into a 64x64 box with LANCZOS, pastes it centred on a fully
    transparent 64x64 canvas, and saves the canvas as an optimised PNG.
    The canvas pixels are returned so colour extraction sees exactly
    what is saved (the transparent padding has alpha 0 and is ignored).

    Args:
        data: The raw image file bytes.

    Returns:
        A ``(png_bytes, pixels)`` tuple: the encoded normalised PNG and
        the list of 64x64 ``(r, g, b, a)`` canvas pixels.

    Raises:
        _ImageError: If Pillow cannot decode the bytes, the image has
            more pixels than :data:`Image.MAX_IMAGE_PIXELS` (a
            ``DecompressionBombWarning`` is promoted to an error so
            the 1x-2x band is rejected too), or the image is a
            decompression bomb.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", Image.DecompressionBombWarning
            )
            with Image.open(BytesIO(data)) as img:
                max_pixels = Image.MAX_IMAGE_PIXELS
                if (
                    max_pixels is not None
                    and img.width * img.height > max_pixels
                ):
                    raise _ImageError("too many pixels")
                img.seek(0)
                frame = img.convert("RGBA")
                frame.thumbnail((LOGO_SIZE, LOGO_SIZE), Image.LANCZOS)
                canvas = Image.new(
                    "RGBA", (LOGO_SIZE, LOGO_SIZE), (0, 0, 0, 0)
                )
                offset_x = (LOGO_SIZE - frame.width) // 2
                offset_y = (LOGO_SIZE - frame.height) // 2
                canvas.paste(frame, (offset_x, offset_y))
                raw = canvas.tobytes()
                pixels = [
                    (raw[i], raw[i + 1], raw[i + 2], raw[i + 3])
                    for i in range(0, len(raw), 4)
                ]
                buffer = BytesIO()
                canvas.save(buffer, format="PNG", optimize=True)
                return buffer.getvalue(), pixels
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        ValueError,
    ) as exc:
        detail = str(exc).strip() or type(exc).__name__
        raise _ImageError(detail) from exc


def _validate_and_normalise_image(
    data: bytes, content_type: str
) -> tuple[bytes, list[tuple[int, int, int, int]]]:
    """Validate downloaded image bytes and normalise them (D3/D4).

    Rejects payloads larger than 1 MiB, Content-Type values that do not
    start with ``image/`` and SVG images (``image/svg+xml``), then runs
    :func:`_normalise_logo`.

    Args:
        data: The downloaded response body bytes.
        content_type: The response's Content-Type header value.

    Returns:
        The ``(png_bytes, pixels)`` tuple from :func:`_normalise_logo`.

    Raises:
        _ImageError: If the payload is too large, the content type is
            not an accepted raster image type, or Pillow cannot decode
            it.
    """
    if len(data) > MAX_IMAGE_BYTES:
        raise _ImageError("too large")
    content_type_lower = (content_type or "").strip().lower()
    if not content_type_lower.startswith("image/") or (
        content_type_lower.startswith("image/svg+xml")
    ):
        raise _ImageError(
            f"content type {content_type or 'missing'}"
        )
    return _normalise_logo(data)


def _logo_url_allowed(url: str) -> bool:
    """Return whether ``url`` may be fetched as a logo image.

    Accepts only ``https`` URLs whose host is in
    :data:`ALLOWED_LOGO_HOSTS` (matching the parsed hostname exactly,
    case-insensitively). Anything else — plain HTTP, other hosts,
    ``data:``/relative/malformed URLs — is rejected.

    Args:
        url: The candidate logo URL from the team page.

    Returns:
        ``True`` when the URL is an allowlisted HTTPS URL, else
        ``False``.

    Raises:
        Nothing; malformed URLs return ``False``.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme.lower() != "https":
        return False
    hostname = parts.hostname
    if hostname is None:
        return False
    return hostname.lower() in ALLOWED_LOGO_HOSTS


def _real_fetch_page(url: str) -> str:
    """Fetch one vlr.gg page without the page cache.

    Args:
        url: The absolute page URL to fetch.

    Returns:
        The page HTML as a string.

    Raises:
        vlr.VlrFetchError: If the request fails at the transport or
            HTTP level.
        vlr.VlrBlockedError: If vlr.gg returns 403/429 or repeated 5xx.
    """
    return vlr.fetch_page(url, use_cache=False)


def run_branding(
    *,
    output_dir: Path | str,
    version: str = DEFAULT_VERSION,
    site_version: str = DEFAULT_SITE_VERSION,
    logo_dir: Path | str = DEFAULT_LOGO_DIR,
    max_teams: int = 60,
    retry_after_days: float = 7.0,
    delay: float = 2.0,
    offline: bool = False,
    reextract: bool = False,
    now: Callable[[], datetime] = _utc_now,
    fetch_page: Callable[[str], str] = _real_fetch_page,
    fetch_bytes: Callable[..., tuple[bytes, str]] = vlr.fetch_bytes,
    robots: Callable[[], RobotFileParser] = vlr.fetch_robots_parser,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Run the team-branding fetch/extract/write pipeline (D3-D9).

    Validates any existing artifact first (returning ``2`` without
    touching it or making a network request when invalid), collects
    team ids from the three priority sources, optionally re-extracts
    colours from committed PNGs, selects the eligible teams in order
    (capped by ``max_teams``), fetches robots.txt once when needed, and
    processes each selected team politely. Per-team failures are
    recorded and the run continues; a blocked response stops the run
    with exit ``5`` after writing the progress so far. The artifact is
    written atomically at the end and left untouched when its
    serialised bytes are unchanged.

    Args:
        output_dir: The output directory holding the dataset/site
            subdirectories (relative paths resolve against the repo
            root).
        version: Dataset version subdirectory for
            ``upcoming_fixtures.json``.
        site_version: Site version subdirectory for the artifact,
            ``results_archive.json`` and ``predictions.json``.
        logo_dir: Directory for the normalised PNG logos (relative
            paths resolve against the repo root).
        max_teams: Maximum number of eligible teams to fetch this run.
        retry_after_days: Minimum days before retrying a failed/no_logo
            team.
        delay: Seconds slept before every HTTP request except the first.
        offline: When ``True``, make no network requests at all.
        reextract: When ``True``, recompute colours for every ``ok``
            team from its committed PNG.
        now: Injectable clock returning the current datetime.
        fetch_page: Injectable team-page fetcher (``url -> html``).
        fetch_bytes: Injectable binary fetcher
            (``(url, max_bytes=...) -> (bytes, content_type)``). The
            driver calls it with ``max_bytes=MAX_IMAGE_BYTES``.
        robots: Injectable robots.txt parser fetcher.
        sleep: Injectable sleep callable (``seconds -> None``).

    Returns:
        ``0`` on success (including per-team failures, robots fetch
        failure and offline/nothing-to-do runs), ``2`` when the existing
        artifact is invalid or the final write fails, or ``5`` when
        vlr.gg/the image CDN blocked or rate-limited a request.

    Raises:
        Nothing for expected per-team/network failures; programming
        errors (e.g. bad seam signatures) propagate.
    """
    output_dir_path = _resolve_path(output_dir)
    logo_dir_path = _resolve_path(logo_dir)
    artifact_path = output_dir_path / site_version / ARTIFACT_FILENAME
    now_dt = _naive_utc(now())

    teams_data, artifact_error = _load_existing_artifact(artifact_path)
    if artifact_error is not None or teams_data is None:
        logger.error("invalid existing artifact: %s", artifact_error)
        return 2

    team_ids = _collect_team_ids(
        output_dir_path, version, site_version
    )
    considered = len(team_ids)

    if reextract:
        for team_id, entry in teams_data.items():
            if not isinstance(entry, dict):
                continue
            if entry.get("status") != "ok":
                continue
            png_path = logo_dir_path / f"{team_id}.png"
            try:
                png_data = png_path.read_bytes()
            except OSError as exc:
                logger.warning(
                    "reextract: could not read %s (%s); skipped",
                    png_path,
                    exc,
                )
                continue
            try:
                pixels = _normalise_logo(png_data)[1]
                colors = color.extract_brand_colors(pixels)
            except _ImageError as exc:
                logger.warning(
                    "reextract: could not decode %s (%s); skipped",
                    png_path,
                    exc,
                )
                continue
            entry["primary"] = colors.primary
            entry["secondary"] = colors.secondary
            entry["chromatic_fraction"] = round(
                colors.chromatic_fraction, 3
            )

    fetched = 0
    ok_count = 0
    no_logo_count = 0
    failed_count = 0
    deferred = 0
    blocked = False

    if not offline:
        needing = [
            team_id
            for team_id in team_ids
            if _needs_fetch(
                team_id,
                teams_data.get(team_id),
                now_dt,
                retry_after_days,
                logo_dir_path,
            )
        ]
        selected = needing[:max_teams]
        deferred = max(0, len(needing) - len(selected))
        if deferred:
            logger.info(
                "branding: %d team(s) deferred to the next run "
                "(max-teams=%d)",
                deferred,
                max_teams,
            )
        robots_parser: RobotFileParser | None = None
        if selected:
            try:
                robots_parser = robots()
            except vlr.VlrBlockedError as exc:
                logger.error(
                    "stopping immediately: vlr.gg blocked or "
                    "rate-limited the robots.txt fetch (%s); "
                    "do not retry",
                    exc,
                )
                blocked = True
            except vlr.VlrFetchError as exc:
                logger.warning(
                    "could not fetch robots.txt (%s); skipping all "
                    "team fetches for this run",
                    exc,
                )

        requests_made = 0
        last_attempt = _format_timestamp(now_dt)
        if robots_parser is not None:
            for team_id in selected:
                page_url = scraper_teams.team_page_url(team_id)
                try:
                    vlr.assert_allowed(page_url, robots_parser)
                except vlr.VlrRobotsError as exc:
                    logger.warning(
                        "team %s disallowed by robots.txt: %s",
                        team_id,
                        exc,
                    )
                    teams_data[team_id] = {
                        "attempts": (
                            _attempts_of(teams_data.get(team_id)) + 1
                        ),
                        "chromatic_fraction": None,
                        "last_attempt_at": last_attempt,
                        "last_error": "robots",
                        "logo_path": None,
                        "logo_sha256": None,
                        "logo_source_url": None,
                        "name": None,
                        "primary": None,
                        "secondary": None,
                        "status": "failed",
                        "tag": None,
                    }
                    fetched += 1
                    failed_count += 1
                    continue

                if requests_made:
                    sleep(delay)
                requests_made += 1
                try:
                    html = fetch_page(page_url)
                except vlr.VlrBlockedError as exc:
                    logger.error(
                        "stopping immediately: vlr.gg blocked or "
                        "rate-limited team %s (%s); do not retry",
                        team_id,
                        exc,
                    )
                    blocked = True
                    break
                except vlr.VlrFetchError as exc:
                    error = _format_error("fetch", exc)
                    logger.warning(
                        "team %s page failed: %s", team_id, error
                    )
                    teams_data[team_id] = {
                        "attempts": (
                            _attempts_of(teams_data.get(team_id)) + 1
                        ),
                        "chromatic_fraction": None,
                        "last_attempt_at": last_attempt,
                        "last_error": error,
                        "logo_path": None,
                        "logo_sha256": None,
                        "logo_source_url": None,
                        "name": None,
                        "primary": None,
                        "secondary": None,
                        "status": "failed",
                        "tag": None,
                    }
                    fetched += 1
                    failed_count += 1
                    continue

                try:
                    page = scraper_teams.parse_team_page(html)
                except vlr.VlrParseError as exc:
                    error = _format_error("parse", exc)
                    logger.warning(
                        "team %s page parse failed: %s", team_id, error
                    )
                    teams_data[team_id] = {
                        "attempts": (
                            _attempts_of(teams_data.get(team_id)) + 1
                        ),
                        "chromatic_fraction": None,
                        "last_attempt_at": last_attempt,
                        "last_error": error,
                        "logo_path": None,
                        "logo_sha256": None,
                        "logo_source_url": None,
                        "name": None,
                        "primary": None,
                        "secondary": None,
                        "status": "failed",
                        "tag": None,
                    }
                    fetched += 1
                    failed_count += 1
                    continue

                if page.logo_url is None:
                    teams_data[team_id] = {
                        "attempts": (
                            _attempts_of(teams_data.get(team_id)) + 1
                        ),
                        "chromatic_fraction": None,
                        "last_attempt_at": last_attempt,
                        "last_error": None,
                        "logo_path": None,
                        "logo_sha256": None,
                        "logo_source_url": None,
                        "name": page.name,
                        "primary": None,
                        "secondary": None,
                        "status": "no_logo",
                        "tag": page.tag,
                    }
                    fetched += 1
                    no_logo_count += 1
                    continue

                if not _logo_url_allowed(page.logo_url):
                    error = _format_error(
                        "image", _ImageError("disallowed url")
                    )
                    logger.warning(
                        "team %s logo failed: %s", team_id, error
                    )
                    teams_data[team_id] = {
                        "attempts": (
                            _attempts_of(teams_data.get(team_id)) + 1
                        ),
                        "chromatic_fraction": None,
                        "last_attempt_at": last_attempt,
                        "last_error": error,
                        "logo_path": None,
                        "logo_sha256": None,
                        "logo_source_url": page.logo_url,
                        "name": page.name,
                        "primary": None,
                        "secondary": None,
                        "status": "failed",
                        "tag": page.tag,
                    }
                    fetched += 1
                    failed_count += 1
                    continue

                if requests_made:
                    sleep(delay)
                requests_made += 1
                try:
                    body, content_type = fetch_bytes(
                        page.logo_url, max_bytes=MAX_IMAGE_BYTES
                    )
                    png_bytes, pixels = _validate_and_normalise_image(
                        body, content_type
                    )
                    colors = color.extract_brand_colors(pixels)
                    png_path = logo_dir_path / f"{team_id}.png"
                    _atomic_write_if_changed(png_path, png_bytes)
                except vlr.VlrBlockedError as exc:
                    logger.error(
                        "stopping immediately: image CDN blocked or "
                        "rate-limited team %s (%s); do not retry",
                        team_id,
                        exc,
                    )
                    blocked = True
                    break
                except (vlr.VlrFetchError, _ImageError, OSError) as exc:
                    error = _format_error("image", exc)
                    logger.warning(
                        "team %s logo failed: %s", team_id, error
                    )
                    teams_data[team_id] = {
                        "attempts": (
                            _attempts_of(teams_data.get(team_id)) + 1
                        ),
                        "chromatic_fraction": None,
                        "last_attempt_at": last_attempt,
                        "last_error": error,
                        "logo_path": None,
                        "logo_sha256": None,
                        "logo_source_url": page.logo_url,
                        "name": page.name,
                        "primary": None,
                        "secondary": None,
                        "status": "failed",
                        "tag": page.tag,
                    }
                    fetched += 1
                    failed_count += 1
                    continue

                teams_data[team_id] = {
                    "attempts": (
                        _attempts_of(teams_data.get(team_id)) + 1
                    ),
                    "chromatic_fraction": round(
                        colors.chromatic_fraction, 3
                    ),
                    "last_attempt_at": last_attempt,
                    "last_error": None,
                    "logo_path": f"logos/{team_id}.png",
                    "logo_sha256": hashlib.sha256(
                        png_bytes
                    ).hexdigest(),
                    "logo_source_url": page.logo_url,
                    "name": page.name,
                    "primary": colors.primary,
                    "secondary": colors.secondary,
                    "status": "ok",
                    "tag": page.tag,
                }
                fetched += 1
                ok_count += 1

    payload = {
        "schema_version": SCHEMA_VERSION,
        "teams": teams_data,
    }
    serialised = (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    try:
        _atomic_write_if_changed(artifact_path, serialised)
    except OSError as exc:
        logger.error(
            "could not write artifact %s: %s", artifact_path, exc
        )
        return 5 if blocked else 2

    logger.info(
        "branding: considered=%d fetched=%d ok=%d no_logo=%d "
        "failed=%d deferred=%d",
        considered,
        fetched,
        ok_count,
        no_logo_count,
        failed_count,
        deferred,
    )
    return 5 if blocked else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fetch_team_branding CLI.

    Parses arguments, configures logging, wires the real network seams
    (:func:`_real_fetch_page`, :func:`scraper.vlr.fetch_bytes`,
    :func:`scraper.vlr.fetch_robots_parser`, :func:`time.sleep` and
    :func:`_utc_now`) and delegates to :func:`run_branding`.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        The exit code from :func:`run_branding`: ``0`` on success,
        ``2`` on an invalid existing artifact or write failure, ``5``
        when blocked/rate-limited. Argparse usage errors raise
        ``SystemExit`` with code 2.

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behavior).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.now is not None:
        fixed_now = args.now

        def _fixed_now() -> datetime:
            """Return the fixed ``--now`` value.

            Returns:
                The parsed fixed datetime.

            Raises:
                Nothing.
            """
            return fixed_now

        now_fn = _fixed_now
    else:
        now_fn = _utc_now

    return run_branding(
        output_dir=args.output_dir,
        version=args.version,
        site_version=args.site_version,
        logo_dir=args.logo_dir,
        max_teams=args.max_teams,
        retry_after_days=args.retry_after_days,
        delay=args.delay,
        offline=args.offline,
        reextract=args.reextract,
        now=now_fn,
        fetch_page=_real_fetch_page,
        fetch_bytes=vlr.fetch_bytes,
        robots=vlr.fetch_robots_parser,
        sleep=time.sleep,
    )


if __name__ == "__main__":
    sys.exit(main())
