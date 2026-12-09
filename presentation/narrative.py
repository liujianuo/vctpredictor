"""P20: deterministic template narrative generator (§10).

Turns an assembled fixture's own displayed numbers into a one-or-two
sentence narrative for the match view, without any model access and
without any LLM. The text is a pure function of the exact numbers the
page already shows (the headline ``p_a_wins_series``, the ranked veto
listing, and the map-leverage table), so it can never disagree with
the tables beneath it.

**Thresholds (D3, chosen in the plan before any real artifact was
inspected — BUILD/FIX must not tune them):**

- ``min_vetos_backing = 2`` — one ranked sequence is an anecdote; a
  map claim needs at least two of the top-N vetos to play it.
- ``flip_min_p_played = 0.25`` — "if the veto reaches X" should
  describe a plausible branch: at least a quarter of the listed mass.
- ``swing_min = 0.05`` — 5 percentage points, the smallest difference
  a reader of whole-percent figures registers as more than rounding.

**Rounding (D5).** ``_pct(x) = floor(x * 100 + 0.5)``, the same IEEE
computation as JavaScript ``Math.round(x * 100)`` that
``SeriesHeadline.formatPercent`` and ``FavouriteBadge`` use, so the
narrative's "55%" is always the headline's "55%". Python ``round()``
(banker's rounding) is never used.

**Branch order (D6), first match wins:**
1. decline — no eligible map (empty table, or every map below the
   backing minimum) → headline alone;
2. flip — the first eligible map (in leverage order) whose
   ``p_a_given_played`` flips the favourite and whose ``p_played``
   reaches the minimum → a "if the veto reaches X" sentence;
3. range — the eligible maps' largest ``|swing|`` reaches the minimum
   → an "odds range" sentence over the ranked listing;
4. little effect — otherwise.

The generator never emits "favours" with a map as its subject and never
uses causal wording (§5.4(b)); comparisons are inclusive (``>=``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from presentation import derived
from utils.config import DEFAULT_CONFIG_PATH, ConfigError


@dataclass(frozen=True)
class NarrativeThresholds:
    """The frozen D3 narrative thresholds (see the module docstring).

    Attributes:
        min_vetos_backing: Minimum ``n_vetos_backing`` for a map to be
            eligible for a claim (an ``int`` >= 1).
        flip_min_p_played: Minimum ``p_played`` for the flip branch to
            fire (a ``float`` in ``(0, 1]``).
        swing_min: Minimum ``|swing|`` for the range branch to fire (a
            ``float`` in ``(0, 1)``).
    """

    min_vetos_backing: int
    flip_min_p_played: float
    swing_min: float


def load_thresholds(path: str | Path | None = None) -> NarrativeThresholds:
    """Load and strictly validate the ``narrative`` config section.

    Reads ``path`` (or :data:`utils.config.DEFAULT_CONFIG_PATH` when
    ``None``), parses it as JSON, and validates the top-level
    ``narrative`` object under the D3 rules. A malformed or missing
    section raises :class:`utils.config.ConfigError` naming the key, so
    the export aborts up front rather than silently using wrong
    thresholds.

    Args:
        path: The config file path; ``None`` means
            :data:`utils.config.DEFAULT_CONFIG_PATH`.

    Returns:
        A :class:`NarrativeThresholds` with the validated values.

    Raises:
        ConfigError: If the file is missing, unreadable or invalid
            JSON; if the root is not an object; if ``narrative`` is
            missing or not an object; if a key is missing or extra; or
            if any value fails its type/range check (each names the
            offending key).
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {config_path}") from exc
    except (OSError, ValueError) as exc:
        raise ConfigError(
            f"config file unreadable or invalid JSON: {config_path}: {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise ConfigError(
            f"config root must be an object, got {type(raw).__name__}"
        )
    section = raw.get("narrative")
    if not isinstance(section, dict):
        raise ConfigError("config missing the 'narrative' object")

    unknown = set(section) - {
        "min_vetos_backing",
        "flip_min_p_played",
        "swing_min",
    }
    if unknown:
        raise ConfigError(
            f"unknown narrative config key(s): {sorted(unknown)}"
        )
    for key in ("min_vetos_backing", "flip_min_p_played", "swing_min"):
        if key not in section:
            raise ConfigError(f"narrative config missing key: {key!r}")

    min_vetos_backing = section["min_vetos_backing"]
    if (
        isinstance(min_vetos_backing, bool)
        or not isinstance(min_vetos_backing, int)
        or min_vetos_backing < 1
    ):
        raise ConfigError(
            "narrative.min_vetos_backing must be an int >= 1, got "
            f"{min_vetos_backing!r}"
        )

    flip_min_p_played = section["flip_min_p_played"]
    if (
        isinstance(flip_min_p_played, bool)
        or not isinstance(flip_min_p_played, (int, float))
        or not math.isfinite(flip_min_p_played)
        or not 0 < flip_min_p_played <= 1
    ):
        raise ConfigError(
            "narrative.flip_min_p_played must be a number in (0, 1], "
            f"got {flip_min_p_played!r}"
        )

    swing_min = section["swing_min"]
    if (
        isinstance(swing_min, bool)
        or not isinstance(swing_min, (int, float))
        or not math.isfinite(swing_min)
        or not 0 < swing_min < 1
    ):
        raise ConfigError(
            "narrative.swing_min must be a number in (0, 1), got "
            f"{swing_min!r}"
        )

    return NarrativeThresholds(
        min_vetos_backing=min_vetos_backing,
        flip_min_p_played=float(flip_min_p_played),
        swing_min=float(swing_min),
    )


def _pct(value: float) -> int:
    """Format a probability as a whole percentage, matching the UI.

    ``floor(value * 100 + 0.5)`` is the same IEEE computation as
    JavaScript ``Math.round(value * 100)``, which the frontend's
    ``formatPercent``/``FavouriteBadge`` use, so the narrative and the
    headline can never disagree in the last displayed digit.

    Args:
        value: A probability in ``[0, 1]``.

    Returns:
        The whole-percent integer (e.g. ``_pct(0.125)`` is ``13``,
        ``_pct(0.005)`` is ``1``).

    Raises:
        Nothing.
    """
    return math.floor(value * 100 + 0.5)


def _headline(team_a: str, team_b: str, p: float) -> str:
    """Build the headline sentence for one fixture's overall favourite.

    Uses the same favourite-side rule as ``FavouriteBadge.favouriteSide``:
    side A above 0.5, side B below 0.5, and level at exactly 0.5.

    Args:
        team_a: Team A's display name.
        team_b: Team B's display name.
        p: ``overall.p_a_wins_series``.

    Returns:
        The headline sentence, always ending in a full stop.

    Raises:
        Nothing.
    """
    if p > 0.5:
        return f"{team_a} is favoured at {_pct(p)}%."
    if p < 0.5:
        return f"{team_b} is favoured at {_pct(1 - p)}%."
    return f"{team_a} and {team_b} are level at 50%."


def build_narrative(
    fixture: Mapping[str, Any],
    thresholds: NarrativeThresholds,
) -> str:
    """Build the deterministic narrative for one assembled fixture.

    Reads only the displayed numbers — ``team_a.name``, ``team_b.name``,
    ``overall.p_a_wins_series``, ``top_vetos[].p_a_wins_series`` and the
    ``map_leverage[]`` table — and applies the D6 four-branch selection
    (see the module docstring) to produce one or two sentences. The
    sentence is a function of the exact numbers the page shows, never of
    hidden model internals.

    Args:
        fixture: An assembled
            :class:`presentation.contract.Fixture`-shaped mapping
            (anything with the five key groups above).
        thresholds: The validated :class:`NarrativeThresholds`.

    Returns:
        The narrative string (never empty for schema-valid input; the
        decline branch is at least the headline sentence).

    Raises:
        KeyError: If ``fixture`` lacks any required key (team_a/team_b
            names, ``overall.p_a_wins_series``, a ``top_vetos`` entry's
            ``p_a_wins_series``, or a ``map_leverage`` entry's
            ``n_vetos_backing``/``p_played``/``p_a_given_played``/
            ``swing``/``map_name``) — propagated unchanged from the
            subscript, signalling a malformed fixture.
        TypeError: If a required value has the wrong type (e.g. a
            non-float probability) — propagated unchanged.
    """
    team_a = fixture["team_a"]["name"]
    team_b = fixture["team_b"]["name"]
    p = float(fixture["overall"]["p_a_wins_series"])
    headline = _headline(team_a, team_b, p)

    eligible = [
        entry
        for entry in fixture["map_leverage"]
        if entry["n_vetos_backing"] >= thresholds.min_vetos_backing
    ]
    if not eligible:
        return headline

    for entry in eligible:
        if (
            derived.favorite_flips(entry["p_a_given_played"], p)
            and entry["p_played"] >= thresholds.flip_min_p_played
        ):
            if entry["p_a_given_played"] > 0.5:
                flipper = team_a
                q = entry["p_a_given_played"]
            else:
                flipper = team_b
                q = 1 - entry["p_a_given_played"]
            return (
                headline[:-1]
                + f" — but if the veto reaches {entry['map_name']}, "
                f"{flipper} becomes the favourite at {_pct(q)}%."
            )

    if max(abs(entry["swing"]) for entry in eligible) >= thresholds.swing_min:
        n = len(fixture["top_vetos"])
        a_side = p >= 0.5
        favourite = team_a if a_side else team_b
        per_entry = [
            float(entry["p_a_wins_series"])
            if a_side
            else 1 - float(entry["p_a_wins_series"])
            for entry in fixture["top_vetos"]
        ]
        lo = _pct(min(per_entry))
        hi = _pct(max(per_entry))
        return (
            headline
            + f" Across the {n} most likely vetos, the odds for "
            f"{favourite} range from {lo}% to {hi}%."
        )

    return headline + " The veto has little effect on the outcome."
