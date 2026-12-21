"""Display-level classifiers for data backing and veto impact (P43/P44).

Pure, standard-library-only logic shared by the export pipeline,
:mod:`presentation.contract` and the rebrand driver. Two levels are
derived in Python and shipped on the wire so the frontend never
thresholds a number:

- ``data_backing``: ``solid`` / ``limited`` / ``no_history`` from the
  weaker side's count of completed maps strictly before the record's
  cutoff. A side with zero completed maps is a cold start.
- ``veto_impact``: ``low`` / ``moderate`` / ``high`` from the
  forecast's ``overall.veto_sensitivity.mean_band_width``.

The thresholds are module constants derived from the live dataset (see
``README.md`` and the P43/P44 plan). ``display_levels`` ships them in the
artifact so the contract validator can check every level against its
inputs.

This module imports nothing from ``presentation`` or any other project
package, so :mod:`presentation.contract` can import it without creating
a cycle.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

logger = logging.getLogger(__name__)

# Veto-impact thresholds: the 0.005-rounded tertiles of the pooled real
# mean_band_width over live fixtures and results forecasts (P44/D1).
VETO_IMPACT_MODERATE_FROM = 0.02
VETO_IMPACT_HIGH_FROM = 0.03

# Data-backing threshold: the median per-appearance prior-map count in
# the live dataset, rounded down to a multiple of 5 (P43/D1).
DATA_BACKING_LIMITED_BELOW_MAPS = 20

# A history lookup maps (team id, cutoff ISO string) to the team's
# (completed matches, completed maps) strictly before the cutoff.
TeamHistory = Callable[[str, str], tuple[int, int]]

# The closed level vocabularies.
DataBackingLevel = Literal["solid", "limited", "no_history"]
VetoImpactLevel = Literal["low", "moderate", "high"]


def _validate_number(value: object, name: str) -> float:
    """Validate a finite, non-boolean numeric value.

    Args:
        value: The candidate numeric value.
        name: The parameter name used in the error message.

    Returns:
        The value as a ``float``.

    Raises:
        ValueError: If ``value`` is a boolean, is not an ``int`` or
            ``float``, or is not finite (NaN or infinity).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(  # noqa: TRY004
            f"{name} must be a number, got {value!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _validate_thresholds(
    moderate_from: object, high_from: object
) -> tuple[float, float]:
    """Validate the veto-impact thresholds.

    Args:
        moderate_from: The lower threshold (``moderate`` from here).
        high_from: The upper threshold (``high`` from here).

    Returns:
        The two thresholds as finite floats.

    Raises:
        ValueError: If either threshold is not a finite number, or if
            they do not satisfy ``0 < moderate_from < high_from``.
    """
    moderate = _validate_number(moderate_from, "moderate_from")
    high = _validate_number(high_from, "high_from")
    if not (0 < moderate < high):
        raise ValueError(
            "thresholds must satisfy 0 < moderate_from < high_from, "
            f"got moderate_from={moderate_from!r} "
            f"high_from={high_from!r}"
        )
    return moderate, high


def _validate_count(value: object, name: str) -> int:
    """Validate a non-negative integer count (never a bool).

    Args:
        value: The candidate count.
        name: The parameter name used in the error message.

    Returns:
        The validated integer count.

    Raises:
        ValueError: If ``value`` is a boolean, is not an ``int``, or is
            negative.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(  # noqa: TRY004
            f"{name} must be an integer, got {value!r}"
        )
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return value


def veto_impact_level(
    mean_band_width: float,
    *,
    moderate_from: float = VETO_IMPACT_MODERATE_FROM,
    high_from: float = VETO_IMPACT_HIGH_FROM,
) -> VetoImpactLevel:
    """Classify a forecast's veto impact from its mean veto band width.

    The rule is piecewise on the half-open intervals: ``low`` when
    ``mean_band_width < moderate_from``, ``moderate`` when
    ``moderate_from <= mean_band_width < high_from``, and ``high`` when
    ``mean_band_width >= high_from``.

    Args:
        mean_band_width: The forecast's
            ``overall.veto_sensitivity.mean_band_width``.
        moderate_from: The lower threshold (keyword-only; defaults to
            :data:`VETO_IMPACT_MODERATE_FROM`).
        high_from: The upper threshold (keyword-only; defaults to
            :data:`VETO_IMPACT_HIGH_FROM`).

    Returns:
        One of ``"low"``, ``"moderate"`` or ``"high"``.

    Raises:
        ValueError: If ``mean_band_width`` is not a finite non-negative
            number (booleans are rejected), or if the thresholds do not
            satisfy ``0 < moderate_from < high_from``.
    """
    moderate, high = _validate_thresholds(moderate_from, high_from)
    width = _validate_number(mean_band_width, "mean_band_width")
    if width < 0:
        raise ValueError(
            f"mean_band_width must be non-negative, got "
            f"{mean_band_width!r}"
        )
    if width < moderate:
        return "low"
    if width < high:
        return "moderate"
    return "high"


def data_backing_level(
    maps_a: int,
    maps_b: int,
    *,
    limited_below: int = DATA_BACKING_LIMITED_BELOW_MAPS,
) -> DataBackingLevel:
    """Classify data backing from both teams' prior completed map counts.

    The weaker (smaller) side decides: ``no_history`` when the minimum
    is zero, ``limited`` when the minimum is below ``limited_below``,
    and ``solid`` otherwise.

    Args:
        maps_a: Team A's completed-map count strictly before the
            cutoff.
        maps_b: Team B's completed-map count strictly before the
            cutoff.
        limited_below: The exclusive upper bound for ``limited``
            (keyword-only; defaults to
            :data:`DATA_BACKING_LIMITED_BELOW_MAPS`).

    Returns:
        One of ``"solid"``, ``"limited"`` or ``"no_history"``.

    Raises:
        ValueError: If either count is negative, a boolean, or not an
            integer, or if ``limited_below`` is a boolean, not an
            integer, or below 1.
    """
    if (
        isinstance(limited_below, bool)
        or not isinstance(limited_below, int)
        or limited_below < 1
    ):
        raise ValueError(
            "limited_below must be an integer >= 1, got "
            f"{limited_below!r}"
        )
    count_a = _validate_count(maps_a, "maps_a")
    count_b = _validate_count(maps_b, "maps_b")
    weaker = min(count_a, count_b)
    if weaker == 0:
        return "no_history"
    if weaker < limited_below:
        return "limited"
    return "solid"


def build_data_backing(
    history_a: tuple[int, int],
    history_b: tuple[int, int],
    *,
    limited_below: int = DATA_BACKING_LIMITED_BELOW_MAPS,
) -> dict:
    """Build a wire ``DataBacking`` dict from two sides' histories.

    Each history is a ``(matches, maps)`` pair of completions strictly
    before the record's cutoff. A side is ``cold_start`` iff it has
    zero completed maps; the top-level ``cold_start`` is the OR of the
    two sides and the ``level`` comes from
    :func:`data_backing_level` over the two map counts.

    Args:
        history_a: Team A's ``(matches, maps)`` pair.
        history_b: Team B's ``(matches, maps)`` pair.
        limited_below: The exclusive upper bound for ``limited``
            (keyword-only).

    Returns:
        A ``DataBacking`` dict with ``level``, ``team_a``,
        ``team_b`` and ``cold_start``.

    Raises:
        ValueError: If either history is not a two-item pair, or if any
            count is negative, a boolean, or not an integer, or if
            ``limited_below`` is invalid (propagated from
            :func:`data_backing_level`).
    """
    side_a = _unpack_history(history_a, "history_a")
    side_b = _unpack_history(history_b, "history_b")
    matches_a, maps_a = side_a
    matches_b, maps_b = side_b
    level = data_backing_level(
        maps_a, maps_b, limited_below=limited_below
    )
    cold_a = maps_a == 0
    cold_b = maps_b == 0
    return {
        "level": level,
        "team_a": {
            "matches": matches_a,
            "maps": maps_a,
            "cold_start": cold_a,
        },
        "team_b": {
            "matches": matches_b,
            "maps": maps_b,
            "cold_start": cold_b,
        },
        "cold_start": cold_a or cold_b,
    }


def _unpack_history(
    history: tuple[int, int], name: str
) -> tuple[int, int]:
    """Validate and unpack one team's ``(matches, maps)`` history.

    Args:
        history: The candidate two-item ``(matches, maps)`` sequence.
        name: The parameter name used in the error message.

    Returns:
        The validated ``(matches, maps)`` pair of non-negative ints.

    Raises:
        ValueError: If ``history`` is not a two-item sequence, or if
            either count is negative, a boolean, or not an integer.
    """
    if isinstance(history, (str, bytes)) or not isinstance(
        history, Sequence
    ):
        raise ValueError(  # noqa: TRY004
            f"{name} must be a (matches, maps) pair, got {history!r}"
        )
    if len(history) != 2:
        raise ValueError(
            f"{name} must be a (matches, maps) pair, got {history!r}"
        )
    matches = _validate_count(history[0], f"{name} matches")
    maps = _validate_count(history[1], f"{name} maps")
    return matches, maps


def display_levels() -> dict:
    """Return the artifact's ``display_levels`` block from the constants.

    Args:
        Nothing.

    Returns:
        A fresh ``DisplayLevels`` dict: ``data_backing`` with
        ``limited_below_maps`` and ``veto_impact`` with
        ``moderate_from`` / ``high_from``, all read from this module's
        constants.
    """
    return {
        "data_backing": {
            "limited_below_maps": DATA_BACKING_LIMITED_BELOW_MAPS,
        },
        "veto_impact": {
            "moderate_from": VETO_IMPACT_MODERATE_FROM,
            "high_from": VETO_IMPACT_HIGH_FROM,
        },
    }


def _lookup_backing(
    team_history: TeamHistory | None,
    team_a_id: object,
    team_b_id: object,
    cutoff: object,
) -> tuple[dict | None, Exception | None]:
    """Compute one record's ``data_backing`` fail-soft.

    Args:
        team_history: The history lookup, or ``None`` (not computed).
        team_a_id: Team A's query id.
        team_b_id: Team B's query id.
        cutoff: The cutoff ISO string passed to the lookup.

    Returns:
        A ``(backing, error)`` pair: ``(None, None)`` when no lookup is
        available, ``(dict, None)`` on success, or ``(None, exc)`` when
        the lookup or backing build raised one of the fail-soft
        exceptions.

    Raises:
        Nothing: ``KeyError``, ``ValueError``, ``TypeError`` and
            ``OSError`` are captured and returned in the pair.
    """
    if team_history is None:
        return None, None
    try:
        history_a = team_history(str(team_a_id), str(cutoff))
        history_b = team_history(str(team_b_id), str(cutoff))
        backing = build_data_backing(history_a, history_b)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        return None, exc
    return backing, None


def _backing_stat_key(backing: dict | None) -> str:
    """Return the stats key for one computed backing dict.

    Args:
        backing: A ``DataBacking`` dict, or ``None`` when not computed.

    Returns:
        ``"backing_null"`` for ``None``, else ``"backing_<level>"``.

    Raises:
        KeyError: If a non-null backing dict lacks the ``level`` key.
    """
    if backing is None:
        return "backing_null"
    return f"backing_{backing['level']}"


def apply_display_levels(
    fixtures: Sequence[Mapping],
    results: Sequence[Mapping],
    *,
    generated_at: str,
    team_history: TeamHistory | None = None,
) -> tuple[list, list, dict]:
    """Attach ``veto_impact`` and ``data_backing`` to records.

    Returns new record dicts without mutating the inputs. Every fixture
    gets ``veto_impact`` from its
    ``overall.veto_sensitivity.mean_band_width`` and ``data_backing``
    from ``team_history(team_id, generated_at)`` for both teams. Every
    result whose ``forecast`` is not ``None`` gets the same two keys
    inside a copied ``forecast`` dict, using ``forecast["cutoff"]`` as
    the cutoff; a result with ``forecast: None`` is copied untouched.
    When ``team_history`` is ``None`` every ``data_backing`` is
    ``None``. A lookup raising ``KeyError``, ``ValueError``,
    ``TypeError`` or ``OSError`` yields ``None`` for that record and
    one aggregated WARNING per pass; a malformed ``mean_band_width``
    propagates ``ValueError``.

    Args:
        fixtures: The upcoming fixture record mappings.
        results: The completed-result record mappings.
        generated_at: The artifact's ISO-8601 generation timestamp, used
            as the fixture cutoff.
        team_history: The ``(team id, cutoff) -> (matches, maps)``
            lookup, or ``None`` to ship null data backing.

    Returns:
        A ``(new_fixtures, new_results, stats)`` tuple where the new
        lists contain copied records and ``stats`` counts
        ``backing_solid``, ``backing_limited``, ``backing_no_history``,
        ``backing_null``, ``veto_low``, ``veto_moderate`` and
        ``veto_high`` across fixtures and non-null forecasts.

    Raises:
        ValueError: If a record's ``mean_band_width`` is not a finite
            non-negative number (propagated from
            :func:`veto_impact_level`).
        KeyError: If a fixture or forecast lacks the ``overall`` /
            ``veto_sensitivity`` / ``mean_band_width`` structure.
    """
    stats = {
        "backing_solid": 0,
        "backing_limited": 0,
        "backing_no_history": 0,
        "backing_null": 0,
        "veto_low": 0,
        "veto_moderate": 0,
        "veto_high": 0,
    }
    failures = 0
    first_error: Exception | None = None

    def _record(
        mean_band_width: object,
        team_a_id: object,
        team_b_id: object,
        cutoff: object,
    ) -> tuple[VetoImpactLevel, dict | None, Exception | None]:
        """Classify veto impact and look up backing for one record.

        Classifies the record's veto impact from ``mean_band_width`` via
        :func:`veto_impact_level` and looks up its ``data_backing`` via
        :func:`_lookup_backing` using the enclosing pass's
        ``team_history`` lookup and the two team ids. The backing lookup
        is fail-soft: lookup or backing-construction errors are returned
        in the result pair rather than raised, so the caller can count
        them and log one aggregated WARNING per pass.

        Args:
            mean_band_width: The record's
                ``overall.veto_sensitivity.mean_band_width`` value.
            team_a_id: Team A's query id (converted to ``str`` by the
                history lookup).
            team_b_id: Team B's query id (converted to ``str`` by the
                history lookup).
            cutoff: The cutoff ISO string passed to the history lookup
                (``generated_at`` for fixtures, ``forecast["cutoff"]``
                for results).

        Returns:
            A ``(impact, backing, error)`` 3-tuple where ``impact`` is
            the ``"low"``/``"moderate"``/``"high"`` veto-impact level,
            ``backing`` is the ``data_backing`` dict or ``None`` when
            not computed or on a lookup failure, and ``error`` is the
            captured fail-soft exception (``KeyError``, ``ValueError``,
            ``TypeError`` or ``OSError``) or ``None`` on success.

        Raises:
            ValueError: If ``mean_band_width`` is not a finite
                non-negative number (propagated from
                :func:`veto_impact_level`).
        """
        impact = veto_impact_level(mean_band_width)
        backing, error = _lookup_backing(
            team_history, team_a_id, team_b_id, cutoff
        )
        return impact, backing, error

    new_fixtures: list[dict] = []
    for record in fixtures:
        fixture = dict(record)
        overall = fixture["overall"]
        width = overall["veto_sensitivity"]["mean_band_width"]
        impact, backing, error = _record(
            width,
            fixture["team_a"]["id"],
            fixture["team_b"]["id"],
            generated_at,
        )
        if error is not None:
            failures += 1
            if first_error is None:
                first_error = error
        fixture["veto_impact"] = impact
        fixture["data_backing"] = backing
        stats[f"veto_{impact}"] += 1
        stats[_backing_stat_key(backing)] += 1
        new_fixtures.append(fixture)

    new_results: list[dict] = []
    for record in results:
        result = dict(record)
        forecast = record.get("forecast")
        if forecast is not None:
            new_forecast = dict(forecast)
            overall = new_forecast["overall"]
            width = overall["veto_sensitivity"]["mean_band_width"]
            impact, backing, error = _record(
                width,
                record["team_a"]["id"],
                record["team_b"]["id"],
                new_forecast["cutoff"],
            )
            if error is not None:
                failures += 1
                if first_error is None:
                    first_error = error
            new_forecast["veto_impact"] = impact
            new_forecast["data_backing"] = backing
            stats[f"veto_{impact}"] += 1
            stats[_backing_stat_key(backing)] += 1
            result["forecast"] = new_forecast
        new_results.append(result)

    if failures:
        logger.warning(
            "data backing not computed for %d record(s) "
            "(first error: %s)",
            failures,
            first_error,
        )
    return new_fixtures, new_results, stats
