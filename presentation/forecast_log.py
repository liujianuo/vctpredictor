"""Pure forecast-log logic for freezing live predictions at export time (P30).

The append-only forecast log, ``data/<version>/forecast_log.jsonl``,
holds one JSON object per line; each line is a frozen copy of an
exported fixture's prediction together with the provenance needed to
render "what we predicted" later (P33/P34). This module is deliberately
*driver-free*: every function is pure over dicts/lists/strings, so
``drivers/append_forecast_log.py`` (the CLI that writes the log) and the
future result-block readers reuse the same entry-building, hashing,
reading and live-forecast-selection logic without any ``drivers/``
import (module-boundary rule: ``presentation/`` may import only
``utils/`` and the standard library; this module needs only the
standard library).

Entry shape (D3). One JSON object per line, written with
``json.dumps(entry, sort_keys=True, ensure_ascii=False)`` so the on-disk
key order is alphabetical. The eleven keys are, as a set,
:data:`REQUIRED_KEYS`:

- ``match_id`` — the fixture's match id (str);
- ``logged_at`` — the artifact's ``generated_at``, verbatim (str);
- ``scheduled_at`` — the fixture's scheduled start, verbatim (str);
- ``event`` — the fixture's event string (str);
- ``team_a_id`` / ``team_b_id`` — ``fixture["team_a"]["id"]`` /
  ``fixture["team_b"]["id"]`` (str);
- ``model_version`` / ``dataset_version`` — the artifact top-level
  provenance strings;
- ``content_hash`` — SHA-256 over the canonical JSON of ``fixture`` +
  ``model_version`` + ``dataset_version`` (D4; ``logged_at`` excluded);
- ``fixture`` — the exported contract ``Fixture`` with team identity
  and display-only event/home fields stripped, D8 (``Team.tag`` /
  ``Team.logo`` / ``Team.color``, ``event_id`` / ``event_key`` /
  ``in_home_window``, and the v7 ``data_backing`` / ``veto_impact``
  are display-only and must not enter frozen forecasts or their
  hashes), so the frozen forecast needs no recomputation;
- ``log_schema`` — the int constant :data:`FORECAST_LOG_SCHEMA` (``1``).

Timestamps are single ISO-8601 strings, not table columns, so they are
parsed with :func:`datetime.datetime.fromisoformat` directly (the
``utils.asof`` table-column convention does not apply). Naive values
only; a timezone-aware or unparseable timestamp raises ``ValueError``.

Schema 2 (P32/D2) adds retrospective entries without touching schema 1.
A schema-2 entry carries the eleven schema-1 keys plus the three
:data:`SCHEMA2_EXTRA_KEYS`: ``forecast_kind`` (always ``"retrospective"``
for entries built by :func:`build_retrospective_entry`),
``cutoff`` (the single as-of/training cutoff instant) and
``provenance`` (a dict describing the fit). Its ``content_hash`` covers
the fixture, model/dataset versions and those three extra keys, while
``logged_at`` remains excluded. Live entries stay schema 1, byte for
byte, and are the only entries considered for deduplication
(:func:`select_new_entries`) or live-forecast selection
(:func:`live_forecast_for`). Live dedupe (M54) takes an exact-hash fast
path and otherwise falls back to :func:`forecast_equivalent`: same
``model_version``/``dataset_version`` and a fixture equal within
:data:`FLOAT_TOLERANCE` per float with exact strings, ints, bools and
structure. Result selection
(:func:`result_forecast_for`) prefers a live pre-match entry, then the
last-in-file retrospective entry whose cutoff precedes the match, and
only then reports a no-forecast reason; the reason vocabulary is
unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

# The forecast-log format version. Kept as an int inside every entry so
# a future format can evolve without breaking old readers. Live entries
# are still written with schema 1; retrospective entries use schema 2.
FORECAST_LOG_SCHEMA = 1

# The schema version of retrospective (P32) entries.
RETROSPECTIVE_LOG_SCHEMA = 2

# Every schema version this module understands.
SUPPORTED_LOG_SCHEMAS = (1, 2)

# The allowed values of a schema-2 entry's ``forecast_kind`` field.
FORECAST_KINDS = ("live", "retrospective")

# The exact D3 key set an entry must carry — no missing keys and no
# extra keys. ``sorted(REQUIRED_KEYS)`` is the on-disk alphabetical
# order produced by ``sort_keys=True``.
REQUIRED_KEYS = frozenset({
    "match_id",
    "logged_at",
    "scheduled_at",
    "event",
    "team_a_id",
    "team_b_id",
    "model_version",
    "dataset_version",
    "content_hash",
    "fixture",
    "log_schema",
})

# The three additional keys a schema-2 retrospective entry carries.
SCHEMA2_EXTRA_KEYS = frozenset({"forecast_kind", "cutoff", "provenance"})

# Display-only fixture keys stripped before freezing (task 129, v6;
# task 132, v7): event identity, the generated_at-relative home-window
# flag, and the display-derived data-backing / veto-impact levels.
DISPLAY_ONLY_FIXTURE_KEYS = frozenset(
    {
        "event_id",
        "event_key",
        "in_home_window",
        "data_backing",
        "veto_impact",
    }
)

# The exact schema-2 key set (14 keys).
REQUIRED_KEYS_V2 = REQUIRED_KEYS | SCHEMA2_EXTRA_KEYS

# Tolerance for treating two fixture floats as the same value (M54/D3).
# Every frozen fixture float is a probability, mass or interval bound in
# [0, 1]; observed cross-machine noise is <= 2.8e-16 and the smallest
# real revision seen was >= 1.7e-3, so 1e-9 sits 7 orders of magnitude
# above the noise and 6 below any real change (and far below the 1e-3
# display precision). Real changes >= 1e-9 still append.
FLOAT_TOLERANCE = 1e-9


def content_hash(
    fixture: dict,
    model_version: str,
    dataset_version: str,
    extra: dict | None = None,
) -> str:
    """Return the SHA-256 content hash of a frozen forecast (D4).

    Hashes the canonical JSON of ``{"fixture": ..., "model_version":
    ..., "dataset_version": ...}`` using ``sort_keys=True``,
    ``separators=(",", ":")`` and ``ensure_ascii=False``, so the hash is
    stable across Python dict key order and changes whenever any
    probability or provenance field changes. ``logged_at`` is deliberately
    *not* an input, so an unchanged forecast hashes the same on every
    run; :func:`select_new_entries` dedupes on this exact hash first and
    otherwise falls back to the tolerant :func:`forecast_equivalent`
    compare (M54). With
    ``extra=None`` the canonical JSON is exactly the schema-1 form, so
    schema-1 hashes are unchanged; with a mapping, its keys are merged
    into that dict (schema-2 retrospective entries hash their
    ``forecast_kind``, ``cutoff`` and ``provenance`` here).

    Args:
        fixture: The exported contract ``Fixture`` dict to freeze.
        model_version: The artifact's ``model_version`` string.
        dataset_version: The artifact's ``dataset_version`` string.
        extra: An optional mapping of extra top-level keys to include in
            the canonical dict, or ``None`` (the schema-1 form).

    Returns:
        The lowercase hexadecimal SHA-256 digest string.

    Raises:
        ValueError: If ``extra`` contains a key colliding with
            ``fixture``, ``model_version`` or ``dataset_version``.
        TypeError: If the canonical payload is not JSON-serializable
            (propagated from :func:`json.dumps`).
    """
    canonical_payload = {
        "fixture": fixture,
        "model_version": model_version,
        "dataset_version": dataset_version,
    }
    if extra is not None:
        collisions = set(extra) & set(canonical_payload)
        if collisions:
            raise ValueError(
                "content_hash extra keys collide with canonical keys: "
                f"{sorted(collisions)}"
            )
        canonical_payload.update(extra)
    canonical = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def freeze_fixture(fixture: dict) -> dict:
    """Return a copy of a fixture with display-only fields stripped (D8).

    Team identity (``tag`` / ``logo`` / ``color``), the display-only
    event/home fields and the v7 ``data_backing`` / ``veto_impact``
    levels (all named in :data:`DISPLAY_ONLY_FIXTURE_KEYS`) are
    display-only and must not enter frozen forecasts or their hashes,
    otherwise every upcoming fixture would be re-logged whenever a
    colour, override, generated_at-relative home-window flag or
    display level changes. Returns a shallow copy of ``fixture`` whose
    ``team_a`` and ``team_b`` are reduced to ``{"id", "name"}`` and
    which omits the display-only keys; the input is not mutated.
    Because v4-v6 fixtures had none of the v7 keys, hashes of existing
    entries are reproduced unchanged.

    Args:
        fixture: The exported contract ``Fixture`` dict to freeze (must
            carry ``team_a`` and ``team_b`` mappings with ``id`` and
            ``name``).

    Returns:
        A new dict: a shallow copy of ``fixture`` with two-key
        ``{"id", "name"}`` team dicts and every display-only key
        (event/home and the v7 display levels) removed.

    Raises:
        KeyError: If ``fixture`` lacks ``team_a``/``team_b`` or either
            team lacks ``id``/``name`` (propagated unchanged; a
            programming error).
    """
    frozen = {
        key: value
        for key, value in fixture.items()
        if key not in DISPLAY_ONLY_FIXTURE_KEYS
    }
    frozen["team_a"] = {
        "id": fixture["team_a"]["id"],
        "name": fixture["team_a"]["name"],
    }
    frozen["team_b"] = {
        "id": fixture["team_b"]["id"],
        "name": fixture["team_b"]["name"],
    }
    return frozen


def build_entry(artifact: dict, fixture: dict) -> dict:
    """Build one forecast-log entry for a fixture (D3).

    Reads ``generated_at`` / ``model_version`` / ``dataset_version`` off
    the artifact and assembles the eleven D3 keys from the fixture. The
    stored and hashed fixture is :func:`freeze_fixture`'s identity-
    stripped copy (D8), so team identity never enters the log. The
    returned dict is JSON-native (no dataclasses), ready for one-line
    serialization by the driver.

    Args:
        artifact: The validated presentation ``Artifact`` dict (must
            carry ``generated_at``, ``model_version`` and
            ``dataset_version``).
        fixture: One exported contract ``Fixture`` dict from
            ``artifact["fixtures"]`` (must carry ``match_id``,
            ``scheduled_at``, ``event``, ``team_a`` and ``team_b``).

    Returns:
        A dict with exactly the :data:`REQUIRED_KEYS` keys, including
        ``"content_hash"`` and ``"log_schema"``; ``"fixture"`` is the
        identity-stripped copy.

    Raises:
        KeyError: If ``artifact`` or ``fixture`` lacks a required key
            (propagated unchanged; the driver validates the artifact
            before calling, so this is a programming error).
    """
    model_version = artifact["model_version"]
    dataset_version = artifact["dataset_version"]
    frozen = freeze_fixture(fixture)
    return {
        "match_id": frozen["match_id"],
        "logged_at": artifact["generated_at"],
        "scheduled_at": frozen["scheduled_at"],
        "event": frozen["event"],
        "team_a_id": frozen["team_a"]["id"],
        "team_b_id": frozen["team_b"]["id"],
        "model_version": model_version,
        "dataset_version": dataset_version,
        "content_hash": content_hash(frozen, model_version, dataset_version),
        "fixture": frozen,
        "log_schema": FORECAST_LOG_SCHEMA,
    }


def build_retrospective_entry(
    fixture: dict,
    *,
    logged_at: str,
    model_version: str,
    dataset_version: str,
    cutoff: str,
    provenance: dict,
) -> dict:
    """Build one schema-2 retrospective forecast-log entry (P32/D2).

    Assembles exactly the fourteen :data:`REQUIRED_KEYS_V2` keys from
    the frozen fixture (identity-stripped via :func:`freeze_fixture`,
    D8) and the retrospective provenance. The entry's ``content_hash``
    covers the stripped fixture, the model/dataset versions and the
    schema-2 extra keys (``forecast_kind``, ``cutoff`` and
    ``provenance``); ``logged_at`` stays excluded. The cutoff must be a
    naive ISO-8601 instant strictly before the fixture's parsed
    ``scheduled_at``.

    Args:
        fixture: The exported contract ``Fixture`` dict to freeze (must
            carry ``match_id``, ``scheduled_at``, ``event``, ``team_a``
            and ``team_b``).
        logged_at: The generation time as a naive ISO-8601 string
            (keyword-only).
        model_version: The retrospective model version string
            (keyword-only).
        dataset_version: The dataset version string (keyword-only).
        cutoff: The single features-and-training as-of instant as a
            naive ISO-8601 string (keyword-only).
        provenance: A dict describing the fit and its inputs
            (keyword-only).

    Returns:
        A dict with exactly the :data:`REQUIRED_KEYS_V2` keys, including
        ``forecast_kind == "retrospective"``, ``log_schema == 2`` and
        the recomputed ``content_hash``.

    Raises:
        ValueError: If ``logged_at``, ``cutoff`` or the fixture's
            ``scheduled_at`` is unparseable or timezone-aware, or if the
            parsed ``cutoff`` is not strictly before ``scheduled_at``.
        TypeError: If ``provenance`` is not a dict.
        KeyError: If ``fixture`` lacks a required key (propagated
            unchanged; a programming error).
    """
    if not isinstance(provenance, dict):
        raise TypeError(
            "provenance must be a dict, got "
            f"{type(provenance).__name__}"
        )
    _parse_naive_datetime(logged_at, "logged_at")
    parsed_cutoff = _parse_naive_datetime(cutoff, "cutoff")
    parsed_scheduled = _parse_naive_datetime(
        fixture["scheduled_at"], "scheduled_at"
    )
    if parsed_cutoff >= parsed_scheduled:
        raise ValueError(
            f"cutoff {cutoff!r} must be strictly before scheduled_at "
            f"{fixture['scheduled_at']!r}"
        )
    extra = {
        "forecast_kind": "retrospective",
        "cutoff": cutoff,
        "provenance": provenance,
    }
    frozen = freeze_fixture(fixture)
    return {
        "match_id": frozen["match_id"],
        "logged_at": logged_at,
        "scheduled_at": frozen["scheduled_at"],
        "event": frozen["event"],
        "team_a_id": frozen["team_a"]["id"],
        "team_b_id": frozen["team_b"]["id"],
        "model_version": model_version,
        "dataset_version": dataset_version,
        "content_hash": content_hash(
            frozen, model_version, dataset_version, extra=extra
        ),
        "fixture": frozen,
        "log_schema": RETROSPECTIVE_LOG_SCHEMA,
        "forecast_kind": "retrospective",
        "cutoff": cutoff,
        "provenance": provenance,
    }


def _parse_naive_datetime(value: str, field: str) -> datetime:
    """Parse an ISO-8601 string as a timezone-naive datetime.

    Timestamps in the forecast log must be naive UTC strings (the
    contract rule); a timezone-aware value is rejected rather than
    silently compared, because mixing naive and aware datetimes raises
    ``TypeError`` at comparison time instead of producing a clear error.

    Args:
        value: The ISO-8601 timestamp string to parse.
        field: The human-readable field name used in error messages
            (e.g. ``"generated_at"``, ``"scheduled_at"``,
            ``"logged_at"``).

    Returns:
        The parsed naive :class:`datetime.datetime`.

    Raises:
        ValueError: If ``value`` is not a valid ISO-8601 datetime or is
            timezone-aware.
    """
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"{field} {value!r} is not a valid ISO-8601 datetime: {exc}"
        ) from exc
    if parsed.tzinfo is not None:
        raise ValueError(
            f"{field} {value!r} is timezone-aware; a naive UTC datetime "
            "is required"
        )
    return parsed


def parse_log_lines(lines: Iterable[str]) -> list[dict]:
    """Strictly parse and validate forecast-log lines (D6).

    Each line must be one JSON object whose ``log_schema`` is in
    :data:`SUPPORTED_LOG_SCHEMAS`. A schema-1 line must carry exactly
    the :data:`REQUIRED_KEYS` keys; a schema-2 line must carry exactly
    :data:`REQUIRED_KEYS_V2`, have ``forecast_kind`` in
    :data:`FORECAST_KINDS`, a parseable naive ``cutoff`` and a dict
    ``provenance``. In both cases the ``content_hash`` must match the
    value recomputed from its ``fixture`` / ``model_version`` /
    ``dataset_version`` (plus the schema-2 extra keys for schema 2). A
    blank line is an error, except that a single trailing newline at
    end-of-file is fine (it is the terminator of the last line, not a
    blank line). Validation is fail-fast: the first malformed line
    raises.

    Args:
        lines: An iterable of line strings. Each element may optionally
            end in ``"\\n"`` (or ``"\\r\\n"``), which is stripped before
            parsing — so both ``["{...}"]`` and ``["{...}\\n"]`` are
            accepted. Blank elements are rejected with their 1-based
            line number.

    Returns:
        A list of parsed entry dicts, in input order.

    Raises:
        ValueError: On the first blank line, non-object JSON line,
            missing/extra key, unsupported ``log_schema``, invalid
            schema-2 field, or mismatched ``content_hash`` — always
            naming the 1-based line number.
    """
    entries = []
    for line_number, raw in enumerate(lines, start=1):
        line = raw
        if line.endswith("\n"):
            line = line[:-1].removesuffix("\r")
        if line.strip() == "":
            raise ValueError(f"forecast log line {line_number} is blank")
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"forecast log line {line_number} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004
                f"forecast log line {line_number} is not a JSON object"
            )
        if "log_schema" not in entry:
            missing = [key for key in REQUIRED_KEYS if key not in entry]
            extra = [key for key in entry if key not in REQUIRED_KEYS]
            raise ValueError(
                f"forecast log line {line_number} has keys "
                f"{sorted(entry)}; expected exactly "
                f"{sorted(REQUIRED_KEYS)} (missing log_schema; "
                f"missing={missing}, extra={extra})"
            )
        schema = entry["log_schema"]
        if schema not in SUPPORTED_LOG_SCHEMAS:
            raise ValueError(
                f"forecast log line {line_number} has log_schema "
                f"{schema!r}; expected one of "
                f"{list(SUPPORTED_LOG_SCHEMAS)}"
            )
        expected_keys = (
            REQUIRED_KEYS if schema == 1 else REQUIRED_KEYS_V2
        )
        missing = [key for key in expected_keys if key not in entry]
        extra = [key for key in entry if key not in expected_keys]
        if missing or extra:
            raise ValueError(
                f"forecast log line {line_number} has keys "
                f"{sorted(entry)}; expected exactly "
                f"{sorted(expected_keys)}"
            )
        hash_extra = None
        if schema == RETROSPECTIVE_LOG_SCHEMA:
            if entry["forecast_kind"] not in FORECAST_KINDS:
                raise ValueError(
                    f"forecast log line {line_number} has "
                    f"forecast_kind {entry['forecast_kind']!r}; "
                    f"expected one of {list(FORECAST_KINDS)}"
                )
            try:
                _parse_naive_datetime(entry["cutoff"], "cutoff")
            except ValueError as exc:
                raise ValueError(
                    f"forecast log line {line_number} has invalid "
                    f"cutoff: {exc}"
                ) from exc
            if not isinstance(entry["provenance"], dict):
                raise ValueError(
                    f"forecast log line {line_number} provenance must "
                    "be a JSON object"
                )
            hash_extra = {
                "forecast_kind": entry["forecast_kind"],
                "cutoff": entry["cutoff"],
                "provenance": entry["provenance"],
            }
        expected_hash = content_hash(
            entry["fixture"],
            entry["model_version"],
            entry["dataset_version"],
            extra=hash_extra,
        )
        if entry["content_hash"] != expected_hash:
            raise ValueError(
                f"forecast log line {line_number} content_hash "
                f"{entry['content_hash']!r} does not match recomputed "
                f"{expected_hash!r}"
            )
        entries.append(entry)
    return entries


def read_log(path) -> list[dict]:
    """Read and validate a forecast log from disk (D6).

    Returns an empty list when the file does not exist or is empty (the
    off-season / first-run state); otherwise reads it as UTF-8, drops a
    single trailing ``"\\n"`` (the last line's terminator, so it is not
    treated as a blank line), and splits on ``"\\n"`` only before
    validating every line via :func:`parse_log_lines`. Splitting on
    ``"\\n"`` only — never :meth:`str.splitlines` — matters because
    entries are written with ``ensure_ascii=False``, so characters such
    as U+2028/U+2029/U+0085 that :meth:`str.splitlines` treats as line
    boundaries stay inside one physical line. The file is never repaired
    — any malformed line raises.

    Args:
        path: The forecast-log file path (path-like).

    Returns:
        The parsed list of entry dicts, or ``[]`` when ``path`` does
        not exist or is empty.

    Raises:
        ValueError: On the first malformed line (see
            :func:`parse_log_lines`).
        OSError: If the file exists but cannot be read.
        UnicodeDecodeError: If the file is not valid UTF-8 (propagated
            from :func:`pathlib.Path.read_text`).
    """
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if text == "":
        return []
    text = text.removesuffix("\n")
    return parse_log_lines(text.split("\n"))


def latest_entry_by_match(entries) -> dict[str, dict]:
    """Index the latest (last-on-disk) entry per ``match_id``.

    Entries are append-only and ordered, so the last line for a match is
    that match's most recent logged forecast; this mapping is the dedupe
    reference used by :func:`select_new_entries`.

    Args:
        entries: The list of parsed log entries, in file order.

    Returns:
        A dict mapping each ``match_id`` to its last entry in ``entries``.

    Raises:
        Nothing.
    """
    latest: dict[str, dict] = {}
    for entry in entries:
        latest[entry["match_id"]] = entry
    return latest


def _values_equivalent(a, b) -> bool:
    """Compare two parsed JSON values for forecast equivalence (M54/D2).

    Recursive, pure comparison used by :func:`forecast_equivalent`. The
    rules are:

    - ``bool`` is checked before numbers (it is an ``int`` subclass):
      equivalent only to a bool of equal value, so ``True`` vs ``1`` is
      not equivalent;
    - ``int`` vs ``int``: exact equality;
    - any other number pair (float/float, int/float): NaN equals only
      NaN, an infinity equals only the identical infinity, otherwise
      ``abs(a - b) <= FLOAT_TOLERANCE * max(1.0, abs(a), abs(b))`` (an
      absolute tolerance for ``|x| <= 1``, which covers every frozen
      value today, and a relative one above 1 as a safety net);
    - ``dict``: identical key sets and every value equivalent;
    - ``list``: equal length and elementwise equivalent;
    - anything else (str, None, ...): strict type equality and ``==``.

    Any type mismatch (e.g. None vs a list, str vs a number) is not
    equivalent.

    Args:
        a: The first parsed JSON value (from a logged fixture).
        b: The second parsed JSON value (from a freshly built fixture).

    Returns:
        ``True`` when the two values are equivalent under the rules
        above, otherwise ``False``.

    Raises:
        RecursionError: Only for pathologically nested inputs (the
            recursion mirrors the JSON nesting depth).
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        a_float = float(a)
        b_float = float(b)
        if math.isnan(a_float) or math.isnan(b_float):
            return math.isnan(a_float) and math.isnan(b_float)
        if math.isinf(a_float) or math.isinf(b_float):
            return a_float == b_float
        scale = max(1.0, abs(a_float), abs(b_float))
        return abs(a_float - b_float) <= FLOAT_TOLERANCE * scale
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(_values_equivalent(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_values_equivalent(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def forecast_equivalent(previous: dict, entry: dict) -> bool:
    """Decide whether a live entry repeats its most recent logged one.

    Public pure predicate for schema-1 **live** dedupe only (M54/D4); do
    not use it for schema-2 retrospective entries. The fast path is an
    equal ``content_hash`` (an exact match is always equivalent, so the
    result is behaviour-neutral). Otherwise it requires exact string
    equality of ``model_version`` and ``dataset_version`` (a provenance
    change is always a real change) and a fixture equivalent under
    :func:`_values_equivalent` (equal within :data:`FLOAT_TOLERANCE` per
    float with exact strings, ints, bools and structure).

    Anchor semantics (D5): the caller compares against the latest
    *logged* entry for the match, never the latest *computed* one, so a
    slow drift of sub-tolerance steps accumulates against the logged
    anchor and appends once it exceeds the tolerance, and A -> B -> A
    still logs three entries when A and B differ beyond the tolerance.

    Args:
        previous: The latest logged live entry dict for the match.
        entry: The freshly built entry dict for the same match.

    Returns:
        ``True`` when ``entry`` is equivalent to ``previous`` (equal
        hash, or same model/dataset version and a fixture equivalent
        within :data:`FLOAT_TOLERANCE`), otherwise ``False``.

    Raises:
        KeyError: If either dict lacks ``content_hash``,
            ``model_version``, ``dataset_version`` or ``fixture``.
    """
    if previous["content_hash"] == entry["content_hash"]:
        return True
    if previous["model_version"] != entry["model_version"]:
        return False
    if previous["dataset_version"] != entry["dataset_version"]:
        return False
    return _values_equivalent(previous["fixture"], entry["fixture"])


def select_new_entries(
    artifact: dict, existing: list[dict]
) -> tuple[list[dict], dict]:
    """Choose which fixtures to append to the log (D4/D5, M54).

    Iterates the artifact's fixtures in exported order and, for each:
    skips (counting ``skipped_started``) any fixture whose parsed
    ``scheduled_at <= generated_at``; then skips (counting ``unchanged``)
    any fixture whose most recent existing entry is equivalent under
    :func:`forecast_equivalent` — the same ``content_hash`` (exact-hash
    fast path) or the same model/dataset versions with a fixture equal
    within :data:`FLOAT_TOLERANCE` (tolerant fallback, M54); otherwise
    builds and keeps the entry (counting ``appended``). Dedupe is
    per-match against the latest live entry only, so a forecast sequence
    A -> B -> A still logs three entries when A and B differ beyond the
    tolerance. Only live entries take part in dedupe: retrospective
    (schema-2) entries are filtered out of ``existing`` first, so they
    can never suppress or alter a live append.

    Args:
        artifact: The validated presentation ``Artifact`` dict (must
            carry ``generated_at`` and ``fixtures``).
        existing: The parsed list of already-logged entries, in file
            order (from :func:`read_log`).

    Returns:
        A ``(to_append, counts)`` tuple where ``to_append`` is the list
        of new entry dicts in artifact fixture order, and ``counts`` is
        ``{"appended": int, "unchanged": int, "skipped_started": int}``.

    Raises:
        ValueError: If ``generated_at`` or any fixture's
            ``scheduled_at`` is unparseable or timezone-aware (from
            :func:`_parse_naive_datetime`), or if an existing entry has
            an unsupported schema (from :func:`forecast_provenance`).
        KeyError: If the artifact or a fixture lacks a required key
            (propagated from :func:`build_entry`).
    """
    generated_at = _parse_naive_datetime(
        artifact["generated_at"], "generated_at"
    )
    live_existing = [
        entry
        for entry in existing
        if forecast_provenance(entry)["forecast_kind"] == "live"
    ]
    latest = latest_entry_by_match(live_existing)
    to_append: list[dict] = []
    counts = {"appended": 0, "unchanged": 0, "skipped_started": 0}
    for fixture in artifact["fixtures"]:
        scheduled_at = _parse_naive_datetime(
            fixture["scheduled_at"], "scheduled_at"
        )
        if scheduled_at <= generated_at:
            counts["skipped_started"] += 1
            continue
        entry = build_entry(artifact, fixture)
        previous = latest.get(fixture["match_id"])
        if (
            previous is not None
            and forecast_equivalent(previous, entry)
        ):
            counts["unchanged"] += 1
            continue
        to_append.append(entry)
        counts["appended"] += 1
    return to_append, counts


def live_forecast_for(entries, match_id) -> dict | None:
    """Return a match's live forecast from parsed log entries (D9).

    The live forecast is the entry with the greatest ``logged_at`` among
    entries for ``match_id`` whose ``logged_at < scheduled_at``; an
    entry logged at or after ``scheduled_at`` is not a pre-match forecast
    and is ignored. Retrospective entries (any entry whose
    :func:`forecast_provenance` ``forecast_kind`` is not ``"live"``) are
    skipped entirely — a retrospective entry is never a live forecast.
    Comparisons use parsed naive datetimes, never strings. On an exact
    ``logged_at`` tie the later line (higher index) wins, matching
    append-only file order.

    Args:
        entries: The parsed list of log entries, in file order.
        match_id: The match id to look up.

    Returns:
        The winning live entry dict, or ``None`` when no live entry for
        ``match_id`` is logged strictly before its ``scheduled_at``.

    Raises:
        ValueError: If any considered entry has an unsupported schema
            (from :func:`forecast_provenance`), or its ``logged_at`` or
            ``scheduled_at`` is unparseable or timezone-aware (from
            :func:`_parse_naive_datetime`).
    """
    best: dict | None = None
    best_logged_at: datetime | None = None
    for entry in entries:
        if entry["match_id"] != match_id:
            continue
        if forecast_provenance(entry)["forecast_kind"] != "live":
            continue
        logged_at = _parse_naive_datetime(entry["logged_at"], "logged_at")
        scheduled_at = _parse_naive_datetime(
            entry["scheduled_at"], "scheduled_at"
        )
        if logged_at >= scheduled_at:
            continue
        if best_logged_at is None or logged_at >= best_logged_at:
            best = entry
            best_logged_at = logged_at
    return best


def forecast_provenance(entry: dict) -> dict:
    """Derive a forecast entry's provenance fields (P33/D3, P32/D2).

    For ``log_schema == 1`` entries (all live), every forecast is live
    and its cutoff is its ``logged_at`` instant. For ``log_schema == 2``
    retrospective entries the explicit ``forecast_kind`` and ``cutoff``
    keys are returned verbatim. Any other schema is rejected.

    Args:
        entry: One parsed forecast-log entry dict (must carry
            ``log_schema``, and ``logged_at`` for schema 1;
            ``forecast_kind`` and ``cutoff`` for schema 2).

    Returns:
        A dict ``{"forecast_kind": ..., "cutoff": ...}``: for schema 1
        ``{"forecast_kind": "live", "cutoff": entry["logged_at"]}``;
        for schema 2 the entry's own ``forecast_kind`` and ``cutoff``.

    Raises:
        ValueError: If ``entry``'s ``log_schema`` is not one of
            :data:`SUPPORTED_LOG_SCHEMAS`.
        KeyError: If a schema-1 entry lacks ``logged_at`` or a schema-2
            entry lacks ``forecast_kind`` / ``cutoff``.
    """
    schema = entry.get("log_schema")
    if schema == FORECAST_LOG_SCHEMA:
        return {"forecast_kind": "live", "cutoff": entry["logged_at"]}
    if schema == RETROSPECTIVE_LOG_SCHEMA:
        return {
            "forecast_kind": entry["forecast_kind"],
            "cutoff": entry["cutoff"],
        }
    raise ValueError(
        f"unsupported forecast log_schema {schema!r}; "
        f"supported schemas are {list(SUPPORTED_LOG_SCHEMAS)}"
    )


def retrospective_match_ids(entries) -> set[str]:
    """Return the match ids having a retrospective forecast entry.

    A match counts as having a retrospective forecast when at least one
    parsed log entry for it carries ``log_schema == 2`` and
    ``forecast_kind == "retrospective"``. The batch driver uses this
    set to resume and to compute no-forecast notes.

    Args:
        entries: The parsed list of log entries, in file order.

    Returns:
        A set of ``str`` match ids with at least one schema-2
        retrospective entry.

    Raises:
        Nothing.
    """
    ids: set[str] = set()
    for entry in entries:
        if (
            entry.get("log_schema") == RETROSPECTIVE_LOG_SCHEMA
            and entry.get("forecast_kind") == "retrospective"
        ):
            ids.add(str(entry["match_id"]))
    return ids


def result_forecast_for(
    entries, match_id
) -> tuple[dict | None, str | None]:
    """Select a completed match's forecast from parsed log entries (D4).

    Selection order (P32/D2):

    1. a live pre-match entry from :func:`live_forecast_for` gives
       ``(entry, None)``;
    2. otherwise the last-in-file retrospective entry for the match
       whose parsed ``cutoff`` is strictly before its parsed
       ``scheduled_at`` gives ``(entry, None)``;
    3. otherwise, when no entry exists for the match at all, the reason
       is ``"no_logged_forecast"``;
    4. otherwise the reason is ``"no_pre_match_forecast"``.

    The reason vocabulary is unchanged by the retrospective fallback.

    Note (P33 review): :func:`live_forecast_for` gates on the entry's
    own frozen ``scheduled_at``, not on the actual match date in
    ``matches``. If a match is played earlier than the listing said
    (rescheduled forward), an entry logged after the real start but
    before the stale ``scheduled_at`` still counts as pre-match. This is
    pre-existing P30 semantics.

    Args:
        entries: The parsed list of log entries, in file order.
        match_id: The match id to look up.

    Returns:
        A ``(entry, None)`` tuple with the chosen entry dict, or a
        ``(None, reason)`` tuple with one of the two reason strings
        above.

    Raises:
        ValueError: If any considered entry has an unsupported schema,
            or its timestamps/cutoff are unparseable or timezone-aware
            (propagated from :func:`live_forecast_for` /
            :func:`_parse_naive_datetime`).
    """
    match_entries = [e for e in entries if e["match_id"] == match_id]
    if not match_entries:
        return None, "no_logged_forecast"
    live = live_forecast_for(entries, match_id)
    if live is not None:
        return live, None
    best_retro: dict | None = None
    for entry in match_entries:
        if forecast_provenance(entry)["forecast_kind"] != "retrospective":
            continue
        cutoff = _parse_naive_datetime(entry["cutoff"], "cutoff")
        scheduled_at = _parse_naive_datetime(
            entry["scheduled_at"], "scheduled_at"
        )
        if cutoff < scheduled_at:
            best_retro = entry
    if best_retro is not None:
        return best_retro, None
    return None, "no_pre_match_forecast"
