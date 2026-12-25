"""Cold-side strength imputation from a cold-start prior (task 160).

A pure in-memory leaf module (no file I/O, no CLI, no sibling feature
imports) that propagates a cold-start prior from the Elo column into
the other team-strength features.

A *cold* side is a feature key with no completed match strictly before
the query date — the same condition under which
``features.h2h_context.days_since_last_match`` returns ``None`` (and
``batched_prior_match_flags`` is ``False``). Such a side's Elo in an
as-of replay is exactly its validated prior (or the flat initial rating
1500 when it has no prior), while every other strength feature of that
side takes its neutral league-average value (the value a 1500-rated
team has). Candidate C1 (task 160 plan D2) fills that gap by moving
each strength feature by ``s_j * delta``, where ``delta`` is the
cold-side prior offset difference ``off_A - off_B`` and ``s_j`` is a
label-free ordinary-least-squares slope of feature ``j`` on
``elo_differential`` through the origin.

The module holds:

- :data:`COLD_IMPUTE_FEATURES` — the fixed-order tuple of the six
  strength features C1 imputes;
- :class:`ColdImputePolicy` — a validated, immutable slope set;
- :func:`validate_policy` — the ``None``-or-policy type check;
- :func:`fit_slopes` — the label-free slope fit rule;
- :func:`side_offsets` — per-side cold prior offsets;
- :func:`apply_to_matrix` / :func:`apply_to_vector` — the batched and
  single-row application (bit-identical arithmetic);
- :data:`WORLD_SLOPES` — the frozen live slope tuple (a copy of the
  ``world`` corpus fit);
- :data:`LIVE_POLICY` — the single live switch
  (``ColdImputePolicy(WORLD_SLOPES)`` once task 160 is adopted).

**No-op property.** With flat priors (an empty or absent ``overrides``
mapping) every offset is ``0.0`` and every ``delta`` is ``0.0``, so
C1 changes nothing. The research harnesses on ``data/world_multi`` run
with flat priors and are therefore unaffected.

**Frozen slopes.** :data:`WORLD_SLOPES` is a frozen copy of the
``world`` corpus fit. It is not refitted by daily retrains; the slopes
depend only on the feature definitions and the Elo scale, not on
outcomes.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# The six imputed strength features, in the fixed canonical order
# (task 160 plan D2). Elo already carries the prior; region strength is
# already computed with the priors; the remaining features are not
# team-strength diffs (see the plan for the per-feature reasons).
COLD_IMPUTE_FEATURES: tuple[str, ...] = (
    "map_win_rate_diff",
    "acs_form_diff",
    "rating_form_diff",
    "attack_side_win_rate_diff",
    "signed_margin_diff",
    "first_blood_diff",
)

# The Elo column the slopes are regressed on and the flat starting
# rating a side without a prior carries. Mirrors
# ``features.elo.INITIAL_RATING`` (duplicated here because feature
# modules must not import sibling feature modules; a test asserts the
# two are equal).
INITIAL_RATING = 1500.0

# The name of the Elo column, used only for validation and indexing.
_ELO_FEATURE = "elo_differential"


def _validate_number(value, label: str) -> float:
    """Validate one slope value as a finite non-bool real number.

    Args:
        value: The raw slope value to validate.
        label: The feature name used in the error message.

    Returns:
        The value as a Python ``float``.

    Raises:
        ValueError: If ``value`` is a ``bool``, not a real number, or
            is NaN or infinite.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(  # noqa: TRY004 — D6: ValueError contract
            "cold-impute slope values must be finite real numbers, "
            f"got {value!r} for {label!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(
            "cold-impute slope values must be finite real numbers, "
            f"got {value!r} for {label!r}"
        )
    return number


@dataclass(frozen=True)
class ColdImputePolicy:
    """A validated, immutable set of cold-side imputation slopes.

    Args:
        slopes: A tuple of ``(feature_name, slope)`` pairs in
            :data:`COLD_IMPUTE_FEATURES` order, validated by
            :meth:`__post_init__`.

    Returns:
        Nothing (dataclass constructor builds the frozen instance).

    Raises:
        ValueError: If ``slopes`` is not a tuple of 2-tuples, names an
            unknown or duplicate feature, is out of canonical order,
            or carries a non-real, ``bool`` or non-finite slope.

    Attributes:
        slopes: A tuple of ``(feature_name, slope)`` pairs. Names must
            be distinct members of :data:`COLD_IMPUTE_FEATURES` and
            appear in :data:`COLD_IMPUTE_FEATURES` order; every slope
            must be a finite real number (not a ``bool``). Use
            :meth:`from_mapping` to build one from a name-to-slope
            mapping in canonical order.
    """

    slopes: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        """Validate the slope tuple in place (frozen dataclass hook).

        Checks that ``slopes`` is a tuple of 2-tuples, that every
        feature name is a member of :data:`COLD_IMPUTE_FEATURES` with
        no duplicates, that the names appear in
        :data:`COLD_IMPUTE_FEATURES` order, and that every slope is a
        finite non-bool real number (coerced to ``float``).

        Args:
            Nothing (reads the ``slopes`` dataclass field).

        Returns:
            Nothing; the frozen instance is validated and its slope
            values are normalised to ``float``.

        Raises:
            ValueError: If ``slopes`` is not a tuple of 2-tuples, names
                an unknown or duplicate feature, lists the features out
                of :data:`COLD_IMPUTE_FEATURES` order, or carries a
                non-real, ``bool`` or non-finite slope.
        """
        if not isinstance(self.slopes, tuple):
            raise ValueError(  # noqa: TRY004 — constructor contract
                "ColdImputePolicy.slopes must be a tuple of "
                f"(name, slope) pairs, got {type(self.slopes).__name__}"
            )
        seen: list[str] = []
        normalised: list[tuple[str, float]] = []
        for entry in self.slopes:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError(
                    "ColdImputePolicy.slopes entries must be "
                    f"(name, slope) 2-tuples, got {entry!r}"
                )
            name, value = entry
            if not isinstance(name, str):
                raise ValueError(  # noqa: TRY004 — constructor contract
                    "cold-impute feature names must be strings, got "
                    f"{name!r}"
                )
            if name not in COLD_IMPUTE_FEATURES:
                raise ValueError(
                    f"unknown cold-impute feature {name!r}; expected "
                    f"members of {COLD_IMPUTE_FEATURES}"
                )
            if name in seen:
                raise ValueError(
                    f"duplicate cold-impute feature {name!r}"
                )
            seen.append(name)
            normalised.append((name, _validate_number(value, name)))
        expected_order = [
            name for name in COLD_IMPUTE_FEATURES if name in set(seen)
        ]
        if seen != expected_order:
            raise ValueError(
                "cold-impute features must appear in "
                f"COLD_IMPUTE_FEATURES order {expected_order}, got "
                f"{seen}"
            )
        object.__setattr__(self, "slopes", tuple(normalised))

    @classmethod
    def from_mapping(
        cls, mapping: Mapping[str, float]
    ) -> ColdImputePolicy:
        """Build a policy from a name-to-slope mapping in canonical order.

        Args:
            mapping: A mapping from feature name to slope value. Every
                key must be a member of :data:`COLD_IMPUTE_FEATURES`;
                the constructed slope tuple follows
                :data:`COLD_IMPUTE_FEATURES` order regardless of the
                mapping's iteration order.

        Returns:
            A validated :class:`ColdImputePolicy`.

        Raises:
            TypeError: If ``mapping`` is not a mapping.
            ValueError: If a key is not a member of
                :data:`COLD_IMPUTE_FEATURES` or a value is not a finite
                non-bool real number (propagated from the constructor).
        """
        if not isinstance(mapping, Mapping):
            raise TypeError(
                "cold-impute slopes mapping must be a mapping, got "
                f"{type(mapping).__name__}"
            )
        unknown = [
            key
            for key in mapping
            if not isinstance(key, str)
            or key not in COLD_IMPUTE_FEATURES
        ]
        if unknown:
            raise ValueError(
                f"unknown cold-impute feature(s) {unknown!r}; expected "
                f"members of {COLD_IMPUTE_FEATURES}"
            )
        slopes = tuple(
            (name, mapping[name])
            for name in COLD_IMPUTE_FEATURES
            if name in mapping
        )
        return cls(slopes=slopes)

    def cache_key(self) -> tuple:
        """Return a hashable cache key identifying this policy.

        Args:
            Nothing (reads ``self.slopes``).

        Returns:
            The tuple ``("cold_impute", self.slopes)``, usable as a
            memoisation key suffix.

        Raises:
            Nothing.
        """
        return ("cold_impute", self.slopes)


def validate_policy(policy) -> ColdImputePolicy | None:
    """Validate a cold-impute policy argument.

    Args:
        policy: ``None`` or a :class:`ColdImputePolicy` instance.

    Returns:
        The policy unchanged (``None`` or the ``ColdImputePolicy``).

    Raises:
        TypeError: If ``policy`` is neither ``None`` nor a
            :class:`ColdImputePolicy`.
    """
    if policy is None or isinstance(policy, ColdImputePolicy):
        return policy
    raise TypeError(
        "cold_impute_policy must be None or a ColdImputePolicy, got "
        f"{type(policy).__name__}"
    )


def fit_slopes(
    X: np.ndarray,
    feature_names: Sequence[str],
    both_history_mask: np.ndarray,
) -> ColdImputePolicy:
    """Fit the label-free per-Elo slopes by OLS through the origin.

    For every feature ``j`` in :data:`COLD_IMPUTE_FEATURES` the slope
    is ``s_j = dot(e, x_j) / dot(e, e)`` over the masked rows, where
    ``e`` is the row's ``elo_differential`` column and ``x_j`` its
    feature ``j`` column. The fit uses no outcomes: both columns are
    as-of features known strictly before each row's date.

    Args:
        X: The ``(n, p)`` design matrix (a corpus's adopted-form design,
            built with ``cold_impute_policy=None``).
        feature_names: The ordered feature names (length ``p``), which
            must include ``elo_differential`` and every name in
            :data:`COLD_IMPUTE_FEATURES`.
        both_history_mask: A boolean ``(n,)`` mask selecting the rows
            where both sides have a prior completed match.

    Returns:
        A :class:`ColdImputePolicy` holding all six slopes in
        :data:`COLD_IMPUTE_FEATURES` order.

    Raises:
        ValueError: If ``X`` is not 2-D, its column count disagrees
            with ``feature_names``, a required feature name is missing,
            the mask length disagrees with the row count, the mask is
            empty, ``dot(e, e)`` is zero or non-finite, or any fitted
            slope is non-finite.
    """
    matrix = np.asarray(X, dtype=float)
    names = list(feature_names)
    if matrix.ndim != 2:
        raise ValueError(
            f"X must be a 2-D design matrix, got shape {matrix.shape}"
        )
    n_rows, n_cols = matrix.shape
    if n_cols != len(names):
        raise ValueError(
            f"X has {n_cols} columns but {len(names)} feature names"
        )
    required = (name for name in (_ELO_FEATURE, *COLD_IMPUTE_FEATURES))
    index_by_name: dict[str, int] = {}
    for name in required:
        if name not in names:
            raise ValueError(
                f"feature name {name!r} is missing from feature_names"
            )
        index_by_name[name] = names.index(name)
    mask = np.asarray(both_history_mask)
    if mask.ndim != 1 or mask.shape[0] != n_rows:
        raise ValueError(
            "both_history_mask must be a 1-D mask of length n_rows "
            f"({n_rows}), got shape {mask.shape}"
        )
    bool_mask = mask.astype(dtype=bool, copy=False)
    if not bool(bool_mask.any()):
        raise ValueError(
            "both_history_mask selects no rows; cannot fit slopes"
        )
    e = matrix[bool_mask, index_by_name[_ELO_FEATURE]]
    denom = float(np.dot(e, e))
    if not math.isfinite(denom) or denom == 0.0:
        raise ValueError(
            "cannot fit cold-impute slopes: dot(e, e) is "
            f"{denom!r} (must be finite and non-zero)"
        )
    slopes: list[tuple[str, float]] = []
    for name in COLD_IMPUTE_FEATURES:
        column = matrix[bool_mask, index_by_name[name]]
        slope = float(np.dot(e, column) / denom)
        if not math.isfinite(slope):
            raise ValueError(
                f"non-finite cold-impute slope for {name!r}: {slope!r}"
            )
        slopes.append((name, slope))
    return ColdImputePolicy(slopes=tuple(slopes))


def side_offsets(
    team_ids: Sequence[str],
    has_prior: np.ndarray,
    overrides: Mapping[str, float] | None,
) -> np.ndarray:
    """Return the per-side cold prior offset for each feature key.

    For each key: ``0.0`` when the side has a prior completed match
    (``has_prior`` true); otherwise
    ``overrides.get(str(key), INITIAL_RATING) - INITIAL_RATING``.

    Args:
        team_ids: The feature keys (one per side).
        has_prior: A boolean ``(k,)`` array that is true where the
            corresponding side has a strictly-prior completed match.
        overrides: The validated ``initial_ratings`` mapping, or
            ``None``/an empty mapping for flat priors.

    Returns:
        A ``(k,)`` float numpy array of per-side offsets (``0.0`` for
        every side with history).

    Raises:
        ValueError: If ``team_ids`` and ``has_prior`` differ in length
            or ``has_prior`` is not 1-D.
    """
    ids = list(team_ids)
    prior_flags = np.asarray(has_prior)
    if prior_flags.ndim != 1 or prior_flags.shape[0] != len(ids):
        raise ValueError(
            "has_prior must be a 1-D array matching team_ids length "
            f"({len(ids)}), got shape {prior_flags.shape}"
        )
    flags = prior_flags.astype(dtype=bool, copy=False)
    ratings = overrides or {}
    offsets = np.zeros(len(ids), dtype=float)
    for position, key in enumerate(ids):
        if bool(flags[position]):
            continue
        rating = float(ratings.get(str(key), INITIAL_RATING))
        offsets[position] = rating - INITIAL_RATING
    return offsets


def _feature_index(
    feature_names: Sequence[str], name: str
) -> int:
    """Return the column index of ``name`` or raise ``ValueError``.

    Args:
        feature_names: The ordered feature names the matrix uses.
        name: The feature name to locate.

    Returns:
        The integer column index of ``name``.

    Raises:
        ValueError: If ``name`` is absent from ``feature_names``.
    """
    names = list(feature_names)
    if name not in names:
        raise ValueError(
            f"feature name {name!r} is missing from feature_names"
        )
    return names.index(name)


def _validate_delta(delta: float | np.ndarray, n_rows: int) -> np.ndarray:
    """Validate a delta scalar or vector and normalise it to float.

    Args:
        delta: The cold prior offset differential (a scalar for the
            single-row path, or a ``(n_rows,)`` array for the batched
            path).
        n_rows: The expected length of a vector ``delta``.

    Returns:
        A ``(n_rows,)`` float numpy array of deltas.

    Raises:
        ValueError: If ``delta`` is not scalar or a 1-D array of length
            ``n_rows``, or is non-finite.
    """
    array = np.asarray(delta, dtype=float)
    if array.ndim == 0:
        array = np.full(n_rows, float(array), dtype=float)
    if array.ndim != 1 or array.shape[0] != n_rows:
        raise ValueError(
            f"delta must be scalar or have length {n_rows}, got shape "
            f"{array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("delta must be finite")
    return array


def apply_to_matrix(
    X: np.ndarray,
    feature_names: Sequence[str],
    delta: np.ndarray,
    policy: ColdImputePolicy,
) -> np.ndarray:
    """Apply the cold-side imputation to a batched design matrix.

    Returns a new matrix; every row with ``delta == 0.0`` keeps its
    exact input bytes. For each ``(name, slope)`` in ``policy.slopes``
    the column is updated with ``np.where(delta != 0.0, col + slope *
    delta, col)`` — the same IEEE operation as
    :func:`apply_to_vector`, so the two paths are bit-identical.

    Args:
        X: The ``(n, p)`` design matrix to impute.
        feature_names: The ordered feature names (length ``p``).
        delta: The ``(n,)`` per-row cold prior offset differential.
        policy: The validated :class:`ColdImputePolicy`.

    Returns:
        A new ``(n, p)`` float numpy array with the imputed columns.

    Raises:
        ValueError: If ``X`` is not 2-D, its column count disagrees
            with ``feature_names``, a policy feature name is missing,
            or ``delta`` has the wrong length or is non-finite.
        TypeError: If ``policy`` is not a :class:`ColdImputePolicy`
            (``None`` is rejected here; other invalid types are
            propagated from :func:`validate_policy`).
    """
    checked = validate_policy(policy)
    if checked is None:
        raise TypeError("policy must be a ColdImputePolicy, not None")
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(
            f"X must be a 2-D design matrix, got shape {matrix.shape}"
        )
    n_rows, n_cols = matrix.shape
    names = list(feature_names)
    if n_cols != len(names):
        raise ValueError(
            f"X has {n_cols} columns but {len(names)} feature names"
        )
    deltas = _validate_delta(delta, n_rows)
    result = np.array(matrix, dtype=float, copy=True)
    nonzero = deltas != 0.0
    for name, slope in checked.slopes:
        index = _feature_index(names, name)
        column = result[:, index]
        result[:, index] = np.where(
            nonzero, column + slope * deltas, column
        )
    return result


def apply_to_vector(
    x: np.ndarray,
    feature_names: Sequence[str],
    delta: float,
    policy: ColdImputePolicy,
) -> np.ndarray:
    """Apply the cold-side imputation to one feature vector.

    Returns a new vector; when ``delta == 0.0`` the input bytes are
    preserved exactly. For each ``(name, slope)`` in ``policy.slopes``
    the element is updated with ``x[j] + slope * delta`` under a
    ``delta != 0.0`` guard — the same IEEE operation as
    :func:`apply_to_matrix`.

    Args:
        x: The ``(p,)`` feature vector to impute.
        feature_names: The ordered feature names (length ``p``).
        delta: The scalar cold prior offset differential for this row.
        policy: The validated :class:`ColdImputePolicy`.

    Returns:
        A new ``(p,)`` float numpy array with the imputed elements.

    Raises:
        ValueError: If ``x`` is not 1-D, its length disagrees with
            ``feature_names``, a policy feature name is missing, or
            ``delta`` is non-finite.
        TypeError: If ``policy`` is not a :class:`ColdImputePolicy`
            (``None`` is rejected here; other invalid types are
            propagated from :func:`validate_policy`).
    """
    checked = validate_policy(policy)
    if checked is None:
        raise TypeError("policy must be a ColdImputePolicy, not None")
    vector = np.asarray(x, dtype=float)
    if vector.ndim != 1:
        raise ValueError(
            f"x must be a 1-D feature vector, got shape {vector.shape}"
        )
    names = list(feature_names)
    if vector.shape[0] != len(names):
        raise ValueError(
            f"x has {vector.shape[0]} elements but {len(names)} "
            "feature names"
        )
    deltas = _validate_delta(delta, 1)
    delta_value = float(deltas[0])
    result = np.array(vector, dtype=float, copy=True)
    if delta_value != 0.0:
        for name, slope in checked.slopes:
            index = _feature_index(names, name)
            result[index] = result[index] + slope * delta_value
    return result


# The frozen live slopes: a copy of the world-corpus (E-W) fit of task
# 160 (plan D3/D4), fitted by the task's evaluation fit
# (drivers/evaluate_cold_impute --version world --prior-from 2026-07-01
# --eval-start 2026-04-13; reproduced bit-for-bit at HEAD).
# Corpus: data/world, 1268 played rows dated
# 2026-02-28 to 2026-10-18, both-history fit mask 1159 rows, Elo SD
# 73.05. Per-feature Pearson r with elo_differential on the mask:
# map_win_rate 0.649, acs_form 0.519, rating_form 0.504,
# attack_side 0.570, signed_margin 0.617, first_blood 0.535.
# Not refitted by daily retrains (see the module docstring).
WORLD_SLOPES: tuple[tuple[str, float], ...] = (
    ("map_win_rate_diff", 0.0020424322545525763),
    ("acs_form_diff", 0.09014566191108471),
    ("rating_form_diff", 0.0007389188474081997),
    ("attack_side_win_rate_diff", 0.00040776016697548917),
    ("signed_margin_diff", 0.017064204268501932),
    ("first_blood_diff", 0.0002613497583567106),
)

# The single live switch (task 160 adopted: R1-R3 passed in the E-W,
# E-M and pooled C backtest). Set to ``None`` to disable C1.
LIVE_POLICY: ColdImputePolicy | None = ColdImputePolicy(WORLD_SLOPES)
