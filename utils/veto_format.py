"""Veto actor-order format table (roadmap M47.1d).

The greedy veto simulator (``models/greedy_veto_simulator``) and the
ancestral sampler/enumerator (``models/ancestral_veto_sampler``) share
this leaf module so the actor orders and the stage predicate live in
exactly one place (models -> utils is a legal downward edge). It has no
``utils.*`` or ``features.*`` imports of its own.

Most veto formats alternate strictly by step parity (A B A B A B +
decider). A **Bo5 played as a playoff Grand Final** instead uses the
upper-bracket advantage actor order (A A A B A B + decider), with
team1 / ``team_a`` as A.

Corpus evidence (verified 2026-12-19 from the cached match HTML,
``<div class="match-header-event-series">``: the stage label after
whitespace normalisation):

- v1: 2 Bo5 "Playoffs: Grand Final", 2 Bo5 "Playoffs: Lower Final";
  0 of 102 rows with no label.
- v2: 6 Bo5 GF, 6 Bo5 LF; 0 of 258 rows with no label.
- world2026: 11 Bo5 GF, 11 Bo5 LF; 0 of 502 rows with no label.

Every Bo5 in the corpus is a GF or an LF, and all 11 world2026 GFs act
A A A B A B with team1 = A. No Bo3 or Bo1 carries a "Grand Final"
label. Other labels, such as "Play-Ins: Lower Final" (Bo3) and
"Playoffs: Upper Final" (Bo3), must **not** trigger the advantage.

Design decisions:

- **D1. Format rule.** The advantage applies iff ``best_of == "Bo5"``
  and :func:`is_grand_final` is true for the stage. The predicate
  whitespace-normalises the string, takes the text after the last ``:``
  (or the whole string when it has no colon), strips it, casefolds it,
  and returns ``== "grand final"``. Exact equality is deliberate:
  "Lower Final", "Upper Final" and "Play-Ins: Lower Final" stay
  alternating. A Bo3 or Bo1 Grand Final stays alternating.
- **D2. Unknown stage = current behaviour.** ``None``, ``""`` or a
  whitespace-only stage means "unknown" and yields strict alternation,
  exactly as before. A non-``str``, non-``None`` value raises
  ``ValueError``.
"""

from __future__ import annotations

ALTERNATING_ACTORS: tuple[str | None, ...] = (
    "a",
    "b",
    "a",
    "b",
    "a",
    "b",
    None,
)
"""Strict-parity actor order for every non-advantage format/stage."""

GRAND_FINAL_BO5_ACTORS: tuple[str | None, ...] = (
    "a",
    "a",
    "a",
    "b",
    "a",
    "b",
    None,
)
"""Upper-bracket advantage actor order for a Bo5 Grand Final."""

GRAND_FINAL_LABEL = "grand final"
"""The normalised, casefolded stage tail that triggers the advantage."""


def normalize_series_stage(series_stage: object) -> str | None:
    """Whitespace-normalise a raw vlr series-stage label.

    Args:
        series_stage: The raw stage label (possibly ``None``), e.g.
            ``"Playoffs: \\n\\t\\t Grand Final"``.

    Returns:
        ``None`` when ``series_stage`` is ``None`` or normalises to the
        empty string; otherwise the label with all internal whitespace
        runs collapsed to single spaces and the ends stripped
        (``" ".join(series_stage.split())``).

    Raises:
        ValueError: If ``series_stage`` is neither ``None`` nor a
            ``str``; the message names its type and value.
    """
    if series_stage is None:
        return None
    if not isinstance(series_stage, str):
        raise ValueError(  # noqa: TRY004 — D2: ValueError contract
            "series_stage must be a string or None, got "
            f"{type(series_stage).__name__} {series_stage!r}"
        )
    normalized = " ".join(series_stage.split())
    return normalized or None


def is_grand_final(series_stage: str | None) -> bool:
    """Return whether a series-stage label names a Grand Final.

    Normalises the label via :func:`normalize_series_stage`, takes the
    text after the last ``:`` (or the whole string when there is no
    colon), strips it, casefolds it, and compares for exact equality
    with :data:`GRAND_FINAL_LABEL` (decision D1). Names like "Lower
    Final", "Upper Final" and "Play-Ins: Lower Final" therefore return
    ``False``.

    Args:
        series_stage: The raw series-stage label, or ``None``.

    Returns:
        ``True`` iff the normalised tail equals ``"grand final"``
        (case-insensitively); ``False`` for unknown/blank stages and
        every other label.

    Raises:
        ValueError: If ``series_stage`` is neither ``None`` nor a
            ``str`` (propagated from
            :func:`normalize_series_stage`).
    """
    normalized = normalize_series_stage(series_stage)
    if normalized is None:
        return False
    tail = normalized.rsplit(":", 1)[-1].strip().casefold()
    return tail == GRAND_FINAL_LABEL


def actor_order(
    best_of: str,
    series_stage: str | None = None,
) -> tuple[str | None, ...]:
    """Return the length-7 actor order for a veto format and stage.

    Applies decision D1: returns :data:`GRAND_FINAL_BO5_ACTORS` iff
    ``best_of == "Bo5"`` and :func:`is_grand_final` is true for
    ``series_stage``; otherwise :data:`ALTERNATING_ACTORS` (decision D2:
    an unknown/blank stage yields the current strict alternation).
    ``series_stage`` is validated on every call, including Bo1/Bo3, so a
    non-``str`` stage never slips through the non-Bo5 short-circuit.

    Args:
        best_of: The series length string (``"Bo1"``, ``"Bo3"`` or
            ``"Bo5"``). Not validated here; callers already validate it
            against their own action-sequence table.
        series_stage: The raw series-stage label, or ``None``. A
            non-``str`` value is rejected.

    Returns:
        A 7-element tuple of ``"a"`` / ``"b"`` / ``None`` (the decider
        slot is ``None``), giving the acting side at each step.

    Raises:
        ValueError: If ``series_stage`` is neither ``None`` nor a
            ``str`` (propagated from :func:`normalize_series_stage`,
            called unconditionally before the format check).
    """
    normalized = normalize_series_stage(series_stage)
    if best_of == "Bo5" and is_grand_final(normalized):
        return GRAND_FINAL_BO5_ACTORS
    return ALTERNATING_ACTORS
