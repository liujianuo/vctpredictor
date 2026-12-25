"""Pre-registered temporal-policy CV on world_multi (M43.5a + M43.5c).

**Pre-registered protocol (fixed before the first real run; must not be
changed after it).** Corpus ``world_multi`` truncated to rows dated
before :data:`TUNE_END` (``2026-01-01``; 2026 is M45's untouched
holdout). Tuning folds use the existing M49 expanding-window harness
(``evaluation.region_splits``): weekly windows from
``EVAL_START = 2025-01-01`` to ``TUNE_END``, ``refit_days = 7`` unless
the pre-registered runtime guard fires (if the baseline config's wall
time exceeds :data:`RUNTIME_GUARD_SECONDS`, ``refit_days`` becomes 14
for every config before any candidate is scored; the guard uses runtime
only, never loss). The model form is the adopted ``m48_sep_wide`` with
flat priors (``initial_ratings = None``).

**M43.5 amendment (task 149).** Only the data span and the scoring
start change for the decisive 2023-2025 re-run: ``EVAL_START = 2025-01-01``
stays the module constant and the CLI default, and the decisive run
passes ``--eval-start 2024-01-01`` so 2023 is warm-up only. That is the
amendment applied through a flag, not a post-run constant edit, so the
rule that changing a constant after the first real run is a stop holds.
The decisive run also passes ``--pin-refit-days``: the runtime guard is
disabled and ``refit_days`` stays :data:`DEFAULT_REFIT_DAYS` (7) for
every config ("folds unchanged"); with the flag off the guard behaves
exactly as in task 147. A non-default ``--eval-start`` requires an
explicit ``--report-path`` so task 147's provisional report is kept.
Early-window subsets are per season (:data:`EARLY_SEASON_CUTOFFS`:
2024-04-01 for 2024, 2025-03-03 for 2025); any scored season without
a pre-registered cutoff raises. Input file hashes are recorded in the
report and in the checkpoint fingerprint.

Primary metric: four-way map log loss of the temperature arm
(``map_log_loss``) as the mean over the validation set V (2025 rows
for task 147's provisional run; 2024 + 2025 rows for the decisive
2023-2025 run). Baseline
``BASE`` is the current form: ``half_life = None`` (unweighted) and
``season_policy = None`` (fixed K = 32, start 1500). Comparison: a
paired match-cluster bootstrap of ``delta = loss(candidate) -
loss(BASE)`` on V using ``make_cluster_draws`` +
``paired_bootstrap_delta``, 10 000 draws, seed 2026, one draw matrix
shared by every candidate. ``SE = (ci95_high - ci95_low) / (2 *
1.959964)``. Rule per family: ``chosen = raw_argmin`` iff
``raw_argmin != BASE`` and ``-delta_point > SE``; otherwise ``BASE``
("not supported by CV"). Ties within 1e-12 pick the simpler candidate:
BASE, then regress, then boost (smaller magnitude within a kind); for
half-life the longer value wins. Families are tuned independently
against the same BASE; if both choose a non-BASE value the combination
is run and reported, never selected.

Families: exponential decay half-lives
:data:`HALF_LIFE_GRID` (same grid as task 098; ``inf`` is BASE) via
``models._shared.decay_weights`` with each fit's own latest training
date as ``ref_date`` (the OOF temperature and standardizer stay
unweighted); and the Elo season policy :data:`ELO_POLICY_GRID`
(``features.elo.SeasonPolicy``: partial regression to 1500 and/or a
boosted K for the first N maps per team per season).

Each config's per-row V losses are checkpointed as soon as it finishes
to ``<checkpoint-dir>/<config>.json``; a rerun skips a checkpoint whose
recorded protocol fingerprint matches (grids, ``TUNE_END``, windows,
``refit_days``, form name, git HEAD, runtime guard switch and input
file hashes). Selection, bootstrap and report
assembly read only from the checkpoints. Outputs go under the
gitignored ``data/<version>/`` directory; nothing live changes.

**M43.5b (task 150) era-aware map-scope family.** An additive family
``map_scope`` discounts strictly-prior events on ``map_win_rate_diff``
by an era- or stint-scoped lambda (``features.map_win_rate.MapScopePolicy``).
Its 8-candidate grid is :data:`MAP_SCOPE_GRID` (era/stint times lambda
0, 0.25, 0.5, 0.75) plus BASE (``lambda = 1``, the existing ``None``
path). Ties within ``1e-12`` prefer BASE, then ``stint`` before
``era``, then the larger lambda. BASE must equal task 149's decisive
BASE bit-for-bit. The three-family combined config is reported using
the pre-registered rule (>=2 non-BASE families run ``combined3``;
exactly one is reported by reference; none is null). ``--prior-report``
supplies task 149's parsed report and sha256; it is validated on
protocol, windows, V counts and inputs (git HEAD is ignored).

**M46a (task 152) off-season roster-churn family.** An additive family
``roster_churn`` replaces column 9 (``roster_decay_diff``) with the
opt-in off-season churn estimator (``features.roster_churn``) for the
five-candidate grid :data:`ROSTER_CHURN_GRID` (half-lives 14, 30, 60,
120 and ``inf`` days) plus BASE (``roster_decay``, the existing
column untouched). Ties prefer BASE then the longer half-life. The
shared-matrix reuse condition excludes any spec with a churn policy so
every candidate builds its own X. When BASE is not chosen, two
reported-only follow-ups run: the chosen half-life with
``strict_opener=True`` and the chosen churn policy combined with task
150's chosen map scope (read from and validated against the supplied
``--map-scope-report``; ``git_head`` is ignored). ``--identity-overrides``
supplies the roster overrides (entries carrying ``player_ids``); the
report records its path/sha256 and the fingerprint records the sha256.
2026 is never used and nothing live changes.

**M46b (task 154) churn-scaled Elo family.** An additive family
``churn_elo`` runs the pre-registered grid :data:`CHURN_ELO_GRID`
(rho 0.25, 0.5, 1.0) plus BASE (``no_churn_regression``, the
byte-identical None path); ties prefer BASE then smaller rho. Each
candidate rebuilds its own X. ``--map-scope-report``,
``--roster-churn-report`` and ``--identity-overrides`` are required
and validated before any config runs; the 152 report must have chosen
BASE (otherwise the unimplemented cross follow-up stops). The only
follow-up, run when chosen is non-BASE, is ``<chosen>_x_era_d00``
(chosen churn policy plus 150's chosen map scope). ``churn_elo_events``
and the caveats appear only when the family ran; the fingerprint
carries the churn-Elo grid and the 152 report sha256.

**M46.5 (task 155) player-continuity form family.** An additive
family ``player_continuity`` replaces columns 4/5
(``acs_form_diff`` / ``rating_form_diff``) with
``features.player_form.PlayerContinuityPolicy`` over the
pre-registered grid :data:`PLAYER_CONTINUITY_GRID` (``pc_young``
then ``pc_all``) plus BASE (``team_form``, the byte-identical
``None`` path); ties prefer BASE, then ``pc_young``, then
``pc_all``. Each candidate rebuilds its own X.
``--map-scope-report`` is required and validated before any config
runs (it supplies 150's chosen map scope for the
``<chosen>_x_era_d00`` follow-up). When chosen is non-BASE, two
reported-only follow-ups run: ``<chosen>_strict`` (the same scope
with ``roster_source``
"previous_match") and ``<chosen>_x_era_d00``; the
``strict_reading`` applies the pre-registered 0.5 rule. The
caveats and ``player_continuity_followups`` appear only when the
family ran (the follow-up key is null otherwise); the fingerprint
carries the player-continuity grid.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from drivers.evaluate_region_splits import (
    _align_map_predictions,
    _sanitize_json,
    _window_mask,
    build_feature_rows,
    load_tables,
    make_model_form_config,
)
from drivers.resolve_identities import load_overrides
from drivers.select_half_life import (
    _exclude_maps_with_null_first_blood,
)
from evaluation import region_splits
from features import player_form, roster_churn
from features.elo import SeasonPolicy
from features.map_win_rate import MapScopePolicy
from models import _shared
from utils import asof

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
TUNE_END = "2026-01-01"
EVAL_START = "2025-01-01"
DEFAULT_REFIT_DAYS = 7
GUARDED_REFIT_DAYS = 14
RUNTIME_GUARD_SECONDS = 480.0
DEFAULT_BOOTSTRAP_DRAWS = 10000
DEFAULT_SEED = 2026
PRIMARY_KIND = "temperature"
PRIMARY_METRIC = "map_log_loss"
METRICS = ("map_log_loss", "map_binary_log_loss", "map_rps")
KINDS = ("ordinal", "temperature")
EXPECTED_FORM = "m48_sep_wide"
TIE_TOLERANCE = 1e-12
Z_975 = 1.959964
FIRST_N_MAPS = 6
EARLY_SEASON_CUTOFFS = {2024: "2024-04-01", 2025: "2025-03-03"}
FAMILIES = ("half_life", "elo_season")
KNOWN_FAMILIES = FAMILIES + (
    "map_scope",
    "roster_churn",
    "churn_elo",
    "player_continuity",
    "l2_lambda",
)
TABLE_NAMES = (
    "matches",
    "maps",
    "labels",
    "player_map_stats",
    "veto_actions",
)
INPUT_TABLE_NAMES = (
    "matches",
    "maps",
    "labels",
    "player_map_stats",
    "veto_actions",
    "team_identities",
)

HALF_LIFE_GRID = (
    60.0,
    90.0,
    120.0,
    180.0,
    270.0,
    365.0,
    545.0,
    730.0,
    math.inf,
)

ELO_POLICY_GRID = (
    ("elo_fixed", SeasonPolicy()),
    ("elo_r10", SeasonPolicy(regress_fraction=0.10)),
    ("elo_r25", SeasonPolicy(regress_fraction=0.25)),
    ("elo_r50", SeasonPolicy(regress_fraction=0.50)),
    (
        "elo_b15n6",
        SeasonPolicy(boost_k_multiplier=1.5, boost_maps=6),
    ),
    (
        "elo_b20n6",
        SeasonPolicy(boost_k_multiplier=2.0, boost_maps=6),
    ),
    (
        "elo_b15n12",
        SeasonPolicy(boost_k_multiplier=1.5, boost_maps=12),
    ),
    (
        "elo_b20n12",
        SeasonPolicy(boost_k_multiplier=2.0, boost_maps=12),
    ),
)

MAP_SCOPE_GRID = (
    ("era_d00", MapScopePolicy("era", 0.0)),
    ("era_d25", MapScopePolicy("era", 0.25)),
    ("era_d50", MapScopePolicy("era", 0.5)),
    ("era_d75", MapScopePolicy("era", 0.75)),
    ("stint_d00", MapScopePolicy("stint", 0.0)),
    ("stint_d25", MapScopePolicy("stint", 0.25)),
    ("stint_d50", MapScopePolicy("stint", 0.5)),
    ("stint_d75", MapScopePolicy("stint", 0.75)),
)

# Pre-registered M46a roster-churn grid: (name, half_life_days).
ROSTER_CHURN_GRID = (
    ("churn_h014", 14.0),
    ("churn_h030", 30.0),
    ("churn_h060", 60.0),
    ("churn_h120", 120.0),
    ("churn_hinf", math.inf),
)

# Pre-registered M46b churn-Elo grid: (name, rho).
CHURN_ELO_GRID = (
    ("churn_elo_r025", 0.25),
    ("churn_elo_r050", 0.5),
    ("churn_elo_r100", 1.0),
)

# Pre-registered M46.5 player-continuity grid: (name, scope).
PLAYER_CONTINUITY_GRID = (
    ("pc_young", "young"),
    ("pc_all", "all"),
)

# Pre-registered M56 L2-lambda grid: (name, lambda). BASE is lambda 1.0.
L2_LAMBDA_GRID = (
    ("l2_0p03", 0.03),
    ("l2_0p1", 0.1),
    ("l2_0p3", 0.3),
    ("l2_3", 3.0),
    ("l2_10", 10.0),
)

# Caveats shared by every family run.
CAVEATS = {
    "flat_priors": (
        "Tuning uses flat cold-start priors (initial_ratings=None); the "
        "live form trains with in-corpus priors and tier-2 data is never "
        "loaded."
    ),
    "bo5_gf_exceptions": (
        "The 7 Bo5 Grand-Final veto-order exceptions only matter at "
        "series level; this task is map-level only, so they have no "
        "effect."
    ),
}

# Caveats included only when the elo_season family ran.
ELO_SEASON_CAVEATS = {
    "boost_not_zero_sum": (
        "A boosted Elo update uses each side's own K (Glicko-like), so "
        "it is not zero-sum while a boost is active."
    ),
    "region_offset_not_threaded": (
        "The region-offset path (fold_prior_sd > 0) is not threaded "
        "with SeasonPolicy and is out of scope for this tuning."
    ),
}

# Caveats included only when the half_life family ran.
HALF_LIFE_CAVEATS = {
    "m43_5a_comparison": (
        "The M43.5a v2 result (raw argmin 730 d, SE rule chose inf) is "
        "quoted for comparison only; this re-tune uses world_multi and "
        "the live m48_sep_wide form."
    ),
}

MAP_SCOPE_CAVEATS = {
    "map_scope_p0_unweighted": (
        "The prior p0 is the team's overall all-map, all-era, unweighted "
        "as-of win rate; only the map-specific history is discounted "
        "by lambda."
    ),
    "map_scope_out_of_pool_events": (
        "Literal stint edge cases are applied as pre-registered: an "
        "event whose map is not in its own era's pool is never "
        "same-stint (it always gets lambda), and a query whose map is "
        "not in its era's pool has no same-stint events (every event "
        "gets lambda; at lambda 0 the mean equals p0). world_multi "
        "before 2026 has 8 such boundary-week out-of-pool maps."
    ),
    "map_scope_serving_not_wired": (
        "build_feature_vector and the serving/prediction path are not "
        "threaded with MapScopePolicy; this tuning covers the batched "
        "feature-matrix path only."
    ),
}

CHURN_ELO_CAVEATS = {
    "churn_elo_own_match_opener": (
        "With the own-match opener the opener match's own rows see the "
        "churn regression, using that match's first-map lineup; this "
        "is the same information the identity key already consumes, "
        "contains no outcome data, and rows on the same timestamp of a "
        "different match do not see it."
    ),
    "churn_elo_new_identity_none": (
        "A new identity has no prior entry under its key and gets no "
        "regression: its first map starts at the global initial rating "
        "(1500) under flat priors (or its M55 cold-start prior live), "
        "which is already maximal trust-less discounting; regressing "
        "it would double-count the M55 prior, and the two sets are "
        "disjoint per (identity, season)."
    ),
    "churn_elo_event_definition": (
        "One regression event per (identity key, season), from 152's "
        "own-match opener (overrides applied) and its prev entry; on "
        "world_multi this coincides with 152's per-row D7 opener on "
        "every row (proved in G1b)."
    ),
    "churn_elo_target_global_initial": (
        "The regression target is the validated global initial rating "
        "(1500.0 in every CV call), not initial_ratings or an M55 "
        "prior."
    ),
    "churn_elo_exclusive_with_season_policy": (
        "churn_regression is mutually exclusive with a non-None "
        "season_policy; combinations raise ValueError and are out of "
        "scope (149 chose BASE for the Elo season family)."
    ),
    "churn_elo_serving_not_wired": (
        "build_feature_vector and the serving/prediction path are not "
        "threaded with churn regression; this tuning covers the "
        "batched evaluation path only."
    ),
    "churn_elo_2026_unused": (
        "2026 is spent as the M45 holdout; no 2026 row enters any event "
        "or statistic in this task."
    ),
    "churn_elo_three_candidates": (
        "Three candidates against one SE (see winners_curse)."
    ),
}

PLAYER_CONTINUITY_CAVEATS = {
    "player_continuity_own_match_lineup": (
        "The own-match lineup is the match's own first-map lineup: "
        "it carries no outcome data, is the same information the "
        "identity key already consumes, and live corresponds to "
        "the registered roster / team page read before a debut; "
        "the strict follow-up measures dependence on it."
    ),
    "player_continuity_overrides_not_applied": (
        "Identity overrides are not applied: the form describes "
        "who actually played, so on world_multi only match "
        "427994 side 2 uses the stand-in five that played."
    ),
    "player_continuity_unknown_players_dropped": (
        "Players with no prior corpus map are dropped from the "
        "side mean (implicitly equated with their known "
        "teammates' mean); tier-2 statistics are out of scope."
    ),
    "player_continuity_identity_agnostic_history": (
        "Player histories ignore identity keys: a player's maps "
        "under an old identity, another org, another region or an "
        "international event all count; the key is used only to "
        "pick the side/team_name lineup, count the team window "
        "for young, and find the previous match."
    ),
    "player_continuity_m55_interaction_unmeasured": (
        "M55 seeds the Elo of new keys from players' last team "
        "rating while M46.5 seeds the form columns from players' "
        "own stats; different columns, complementary, but the CV "
        "uses flat priors so the live combination is unmeasured."
    ),
    "player_continuity_rating_nulls": (
        "2024 rating is null on about 26% of rows; per-stat skip "
        "lets a player's rating window reach further back than "
        "the ACS window."
    ),
    "player_continuity_untuned_window": (
        "N=10 and decay=0.9 are M16's documented constants, not "
        "tuned."
    ),
    "player_continuity_serving_not_wired": (
        "build_feature_vector and the serving/prediction path are "
        "not threaded with PlayerContinuityPolicy; this tuning "
        "covers the batched evaluation path only."
    ),
    "player_continuity_2026_unused": (
        "2026 is spent as the M45 holdout; no 2026 row enters any "
        "player-continuity value, loss, statistic or diagnostic "
        "in this task."
    ),
    "player_continuity_two_candidates": (
        "Two candidates against one SE (see winners_curse)."
    ),
}

L2_LAMBDA_CAVEATS = {
    "l2_lambda_world_multi_only": (
        "This family selects the L2 strength for a world_multi-trained "
        "model. Live trains on world (2026 only), so applying a chosen "
        "lambda live needs the corpus transfer check A4."
    ),
    "l2_lambda_temperature_interaction": (
        "The OOF temperature is refit per window per lambda, so lambda "
        "mainly changes relative feature weights and the OOF fit "
        "rather than acting as a direct scale lever."
    ),
    "l2_lambda_serving": (
        "Adopting a lambda means changing ADOPTED_MODEL_FORM to a "
        "named preset (or adding one) plus retraining; the live model "
        "is unchanged by this task."
    ),
    "l2_lambda_t_grid_bounds": (
        "The OOF temperature grid bounds are 0.05 and 20.0; windows "
        "sitting at a bound are flagged in the model-scale study."
    ),
}

ROSTER_CHURN_CAVEATS = {
    "roster_churn_own_match_opener": (
        "With strict_opener=False the first match of a season uses its "
        "own first-map lineup as the opener; this is the same "
        "information the identity key already consumes, contains no "
        "outcome data, and its effect is measured by the strict-opener "
        "follow-up."
    ),
    "roster_churn_new_identity_zero": (
        "Churn is defined only within a continued identity; a rebuilt "
        "roster below the three-player rule is a new identity with no "
        "prior roster, so its churn is zero and M55's cold-start prior "
        "covers it."
    ),
    "roster_churn_serving_not_wired": (
        "build_feature_vector and the serving/prediction path are not "
        "threaded with RosterChurnPolicy; this tuning covers the "
        "batched feature-matrix path only."
    ),
    "roster_churn_2026_unused": (
        "2026 is spent as the M45 holdout; no 2026 row enters any churn "
        "computation, loss, statistic or diagnostic in this task."
    ),
}


@dataclass(frozen=True)
class ConfigSpec:
    """One candidate configuration keyed by a checkpoint name.

    Args:
        name: Unique config name used as the checkpoint file stem.
        family: ``"half_life"``, ``"elo_season"``, ``"map_scope"``,
            ``"combined"``/``"combined3"`` or ``None`` for the shared
            BASE config.
        label: The family-grid label (``"inf"``/float for half-life, the
            Elo grid name for the Elo family, the map-scope grid name
            for map_scope, ``None`` for BASE).
        half_life_days: Finite decay half-life in days, or ``None``.
        season_policy: ``SeasonPolicy`` instance, or ``None`` (BASE and
            the half-life family).
        map_scope_policy: Optional ``MapScopePolicy`` instance (M43.5b).
        roster_churn_policy: Optional ``RosterChurnPolicy`` instance
            (M46a).
        churn_elo_policy: Optional ``ChurnEloPolicy`` instance (M46b).
        player_continuity_policy: Optional
            ``PlayerContinuityPolicy`` instance (M46.5).
        l2_lambda: Optional global L2 strength override (M56).

    Attributes:
        name: Unique config name.
        family: Owning family name or ``None``.
        label: Family-grid label or ``None``.
        half_life_days: Decay half-life in days or ``None``.
        season_policy: Optional Elo season policy.
        map_scope_policy: Optional map-scope policy.
        roster_churn_policy: Optional off-season roster-churn policy.
        churn_elo_policy: Optional churn-Elo policy.
        player_continuity_policy: Optional player-continuity policy.
        l2_lambda: Optional L2 strength override or ``None``.

    Returns:
        Nothing (a frozen dataclass constructed by callers).

    Raises:
        Nothing (no validation in the dataclass).
    """

    name: str
    family: str | None
    label: object
    half_life_days: float | None
    season_policy: SeasonPolicy | None
    map_scope_policy: MapScopePolicy | None = None
    roster_churn_policy: roster_churn.RosterChurnPolicy | None = None
    churn_elo_policy: roster_churn.ChurnEloPolicy | None = None
    player_continuity_policy: (
        player_form.PlayerContinuityPolicy | None
    ) = None
    l2_lambda: float | None = None


def _half_life_label(half_life: float) -> str | float:
    """Return the JSON-serialisable label for a grid half-life.

    Args:
        half_life: A grid entry (positive finite float or ``math.inf``).

    Returns:
        ``"inf"`` for infinity, otherwise ``float(half_life)``.

    Raises:
        Nothing.
    """
    if math.isinf(float(half_life)):
        return "inf"
    return float(half_life)


def _half_life_config_name(half_life: float) -> str:
    """Return the checkpoint config name for a half-life grid entry.

    Args:
        half_life: A grid entry (positive finite float or ``math.inf``).

    Returns:
        ``"base"`` for infinity, else ``"hl<N>"`` with the rounded
        integer day count.

    Raises:
        Nothing.
    """
    if math.isinf(float(half_life)):
        return "base"
    return f"hl{round(float(half_life))}"


def _season_policy_dict(policy: SeasonPolicy | None) -> dict | None:
    """Serialise an optional season policy into a plain dict.

    Args:
        policy: ``None`` or a ``SeasonPolicy``.

    Returns:
        ``None`` for ``None``; otherwise a dict with
        ``regress_fraction``, ``boost_k_multiplier`` and ``boost_maps``.

    Raises:
        Nothing.
    """
    if policy is None:
        return None
    return {
        "regress_fraction": float(policy.regress_fraction),
        "boost_k_multiplier": float(policy.boost_k_multiplier),
        "boost_maps": int(policy.boost_maps),
    }


def _map_scope_policy_dict(
    policy: MapScopePolicy | None,
) -> dict | None:
    """Serialise an optional map-scope policy into a plain dict.

    Args:
        policy: ``None`` or a ``MapScopePolicy``.

    Returns:
        ``None`` for ``None``; otherwise a dict with ``scope`` and
        ``discount``.

    Raises:
        Nothing.
    """
    if policy is None:
        return None
    return {
        "scope": str(policy.scope),
        "discount": float(policy.discount),
    }


def _map_scope_grid_list(grid) -> list[dict]:
    """Serialise a map-scope grid for fingerprints and protocol blocks.

    Args:
        grid: Sequence of ``(name, MapScopePolicy)`` pairs.

    Returns:
        A list of dicts with ``name``, ``scope`` and ``discount`` in
        grid order.

    Raises:
        Nothing.
    """
    return [
        {
            "name": str(name),
            "scope": str(policy.scope),
            "discount": float(policy.discount),
        }
        for name, policy in grid
    ]


def _roster_churn_policy_dict(
    policy: roster_churn.RosterChurnPolicy | None,
) -> dict | None:
    """Serialise an optional roster-churn policy into a plain dict.

    Args:
        policy: ``None`` or a :class:`features.roster_churn.
            RosterChurnPolicy`.

    Returns:
        ``None`` for ``None``; otherwise a dict with ``half_life_days``
        (a float or the string ``"inf"``), ``strict_opener`` and
        ``n_roster_overrides``.

    Raises:
        Nothing.
    """
    if policy is None:
        return None
    return {
        "half_life_days": _half_life_label(policy.half_life_days),
        "strict_opener": bool(policy.strict_opener),
        "n_roster_overrides": len(policy.roster_overrides),
    }


def _roster_churn_grid_list(grid) -> list[dict]:
    """Serialise a roster-churn grid for fingerprints and protocol.

    Args:
        grid: Sequence of ``(name, half_life_days)`` pairs.

    Returns:
        A list of dicts with ``name`` and ``half_life_days`` (float or
        ``"inf"``) in grid order.

    Raises:
        Nothing.
    """
    return [
        {
            "name": str(name),
            "half_life_days": _half_life_label(half_life),
        }
        for name, half_life in grid
    ]


def _churn_elo_policy_dict(
    policy: roster_churn.ChurnEloPolicy | None,
) -> dict | None:
    """Serialise an optional churn-Elo policy into a plain dict.

    Args:
        policy: ``None`` or a
            :class:`features.roster_churn.ChurnEloPolicy`.

    Returns:
        ``None`` for ``None``; otherwise a dict with ``rho`` and
        ``n_roster_overrides``.

    Raises:
        Nothing.
    """
    if policy is None:
        return None
    return {
        "rho": float(policy.rho),
        "n_roster_overrides": len(policy.roster_overrides),
    }


def _churn_elo_grid_list(grid) -> list[dict]:
    """Serialise a churn-Elo grid for fingerprints and protocol.

    Args:
        grid: Sequence of ``(name, rho)`` pairs.

    Returns:
        A list of dicts with ``name`` and ``rho`` in grid order.

    Raises:
        Nothing.
    """
    return [
        {"name": str(name), "rho": float(rho)}
        for name, rho in grid
    ]


def _player_continuity_policy_dict(policy) -> dict | None:
    """Serialise an optional player-continuity policy into a dict.

    Args:
        policy: ``None`` or a
            :class:`features.player_form.PlayerContinuityPolicy`.

    Returns:
        ``None`` for ``None``; otherwise the D12 meta dict with
        ``scope`` and ``roster_source``.

    Raises:
        Nothing.
    """
    if policy is None:
        return None
    return {
        "scope": policy.scope,
        "roster_source": policy.roster_source,
    }


def _player_continuity_grid_list(grid) -> list[dict]:
    """Serialise a player-continuity grid for fingerprints.

    Args:
        grid: Sequence of ``(name, scope)`` pairs.

    Returns:
        A list of dicts with ``name``, ``scope`` and
        ``roster_source`` (always ``"own_match"``) in grid order.

    Raises:
        Nothing.
    """
    return [
        {
            "name": str(name),
            "scope": str(scope),
            "roster_source": "own_match",
        }
        for name, scope in grid
    ]


def _params_dict(spec: ConfigSpec) -> dict:
    """Return the JSON-serialisable params block for a config spec.

    Args:
        spec: The config spec.

    Returns:
        A dict with ``half_life_days`` (``None`` for BASE and Elo
        configs, else a float), ``season_policy`` (``None`` or a policy
        dict), ``map_scope_policy`` (``None`` or a map-scope dict),
        ``roster_churn_policy`` (``None`` or the D13 policy dict),
        ``churn_elo_policy`` (``None`` or its dict),
        ``player_continuity_policy`` (``None`` or the D12 meta
        dict) and, only when it is not ``None``, ``l2_lambda``.

    Raises:
        Nothing.
    """
    params = {
        "half_life_days": (
            None
            if spec.half_life_days is None
            else float(spec.half_life_days)
        ),
        "season_policy": _season_policy_dict(spec.season_policy),
        "map_scope_policy": _map_scope_policy_dict(
            spec.map_scope_policy
        ),
        "roster_churn_policy": _roster_churn_policy_dict(
            spec.roster_churn_policy
        ),
        "churn_elo_policy": _churn_elo_policy_dict(
            spec.churn_elo_policy
        ),
        "player_continuity_policy": (
            _player_continuity_policy_dict(
                spec.player_continuity_policy
            )
        ),
    }
    if spec.l2_lambda is not None:
        params["l2_lambda"] = float(spec.l2_lambda)
    return params


def build_config_specs(
    half_life_grid: Sequence[float],
    elo_policy_grid: Sequence[tuple[str, SeasonPolicy]],
    families: Sequence[str],
    map_scope_grid: Sequence[tuple[str, MapScopePolicy]] = (
        MAP_SCOPE_GRID
    ),
    roster_churn_grid: Sequence[tuple[str, float]] = (
        ROSTER_CHURN_GRID
    ),
    roster_overrides: Sequence[tuple] = (),
    churn_elo_grid: Sequence[tuple[str, float]] = (
        CHURN_ELO_GRID
    ),
    player_continuity_grid: Sequence[tuple[str, str]] = (
        PLAYER_CONTINUITY_GRID
    ),
    l2_lambda_grid: Sequence[tuple[str, float]] = L2_LAMBDA_GRID,
) -> tuple[dict[str, ConfigSpec], dict[str, list[ConfigSpec]]]:
    """Build the unique config specs and ordered per-family curves.

    Args:
        half_life_grid: Candidate half-lives (must include ``math.inf``
            for BASE).
        elo_policy_grid: Pairs ``(name, SeasonPolicy)`` (must include
            ``"elo_fixed"`` for BASE).
        families: Requested family names (subset of
            :data:`KNOWN_FAMILIES`, non-empty).
        map_scope_grid: Pairs ``(name, MapScopePolicy)`` for the
            ``map_scope`` family (default :data:`MAP_SCOPE_GRID`); a
            discount of 1.0 is rejected because BASE is the ``None``
            policy.
        roster_churn_grid: Pairs ``(name, half_life_days)`` for the
            ``roster_churn`` family (default :data:`ROSTER_CHURN_GRID`).
        roster_overrides: Roster overrides attached to every
            roster-churn candidate policy (default empty).
        churn_elo_grid: Pairs ``(name, rho)`` for the ``churn_elo``
            family (default :data:`CHURN_ELO_GRID`).
        player_continuity_grid: Pairs ``(name, scope)`` for the
            ``player_continuity`` family (default
            :data:`PLAYER_CONTINUITY_GRID`); an invalid scope raises
            ``ValueError`` from
            :class:`features.player_form.PlayerContinuityPolicy`.
        l2_lambda_grid: Pairs ``(name, lambda)`` for the ``l2_lambda``
            family (default :data:`L2_LAMBDA_GRID`); values must be
            finite positive reals other than 1.0 (BASE) and names
            unique.

    Returns:
        A ``(specs, family_entries)`` tuple: ``specs`` maps config name
        to :class:`ConfigSpec` (BASE first, then non-base half-life
        configs, then non-base Elo, map-scope and roster-churn
        configs); ``family_entries`` maps each requested family name to
        its ordered list of config specs (BASE included under its
        family label).

    Raises:
        ValueError: If ``families`` is empty or names an unknown
            family; either grid lacks its BASE entry; a map-scope grid
            entry is not a ``MapScopePolicy`` or has discount 1.0; or
            a roster-churn half-life is non-positive, NaN, bool or not
            a real number; or an ``l2_lambda`` grid entry is invalid.
    """
    family_list = tuple(families)
    if not family_list:
        raise ValueError("families must be non-empty")
    for family in family_list:
        if family not in KNOWN_FAMILIES:
            raise ValueError(f"unknown family {family!r}")
    half_life_values = [float(value) for value in half_life_grid]
    if not any(math.isinf(value) for value in half_life_values):
        raise ValueError("half_life_grid must include math.inf (BASE)")
    elo_names = [str(name) for name, _policy in elo_policy_grid]
    if "elo_fixed" not in elo_names:
        raise ValueError("elo_policy_grid must include 'elo_fixed' (BASE)")

    base = ConfigSpec(
        name="base",
        family=None,
        label=None,
        half_life_days=None,
        season_policy=None,
    )
    specs: dict[str, ConfigSpec] = {"base": base}
    family_entries: dict[str, list[ConfigSpec]] = {}
    if "half_life" in family_list:
        entries: list[ConfigSpec] = []
        for half_life in half_life_values:
            if math.isinf(half_life):
                entries.append(base)
                continue
            name = _half_life_config_name(half_life)
            spec = ConfigSpec(
                name=name,
                family="half_life",
                label=_half_life_label(half_life),
                half_life_days=half_life,
                season_policy=None,
            )
            specs[name] = spec
            entries.append(spec)
        family_entries["half_life"] = entries
    if "elo_season" in family_list:
        entries = []
        for raw_name, policy in elo_policy_grid:
            name = str(raw_name)
            if name == "elo_fixed":
                entries.append(base)
                continue
            spec = ConfigSpec(
                name=name,
                family="elo_season",
                label=name,
                half_life_days=None,
                season_policy=policy,
            )
            specs[name] = spec
            entries.append(spec)
        family_entries["elo_season"] = entries
    if "map_scope" in family_list:
        entries = [base]
        for raw_name, policy in map_scope_grid:
            if not isinstance(policy, MapScopePolicy):
                raise ValueError(  # noqa: TRY004 — ValueError contract
                    "map_scope_grid entries must be "
                    f"(name, MapScopePolicy), got {policy!r}"
                )
            if float(policy.discount) == 1.0:
                raise ValueError(
                    "map_scope_grid discount 1.0 is BASE and must "
                    "not be a candidate: "
                    f"{raw_name!r}"
                )
            name = str(raw_name)
            spec = ConfigSpec(
                name=name,
                family="map_scope",
                label=name,
                half_life_days=None,
                season_policy=None,
                map_scope_policy=policy,
            )
            specs[name] = spec
            entries.append(spec)
        family_entries["map_scope"] = entries
    if "roster_churn" in family_list:
        entries = [base]
        for raw_name, half_life in roster_churn_grid:
            policy = roster_churn.RosterChurnPolicy(
                half_life_days=half_life,
                strict_opener=False,
                roster_overrides=roster_overrides,
            )
            name = str(raw_name)
            spec = ConfigSpec(
                name=name,
                family="roster_churn",
                label=name,
                half_life_days=None,
                season_policy=None,
                roster_churn_policy=policy,
            )
            specs[name] = spec
            entries.append(spec)
        family_entries["roster_churn"] = entries
    if "churn_elo" in family_list:
        entries = [base]
        for raw_name, rho in churn_elo_grid:
            policy = roster_churn.ChurnEloPolicy(
                rho=rho,
                roster_overrides=roster_overrides,
            )
            name = str(raw_name)
            spec = ConfigSpec(
                name=name,
                family="churn_elo",
                label=name,
                half_life_days=None,
                season_policy=None,
                churn_elo_policy=policy,
            )
            specs[name] = spec
            entries.append(spec)
        family_entries["churn_elo"] = entries
    if "player_continuity" in family_list:
        entries = [base]
        for raw_name, scope in player_continuity_grid:
            policy = player_form.PlayerContinuityPolicy(
                scope=scope,
                roster_source="own_match",
            )
            name = str(raw_name)
            spec = ConfigSpec(
                name=name,
                family="player_continuity",
                label=name,
                half_life_days=None,
                season_policy=None,
                player_continuity_policy=policy,
            )
            specs[name] = spec
            entries.append(spec)
        family_entries["player_continuity"] = entries
    if "l2_lambda" in family_list:
        validated: list[tuple[str, float]] = []
        seen_names: set[str] = set()
        for raw_name, raw_value in l2_lambda_grid:
            name = str(raw_name)
            if name in seen_names:
                raise ValueError(
                    f"duplicate l2_lambda grid name {name!r}"
                )
            if isinstance(raw_value, bool) or not isinstance(
                raw_value, (int, float)
            ):
                raise ValueError(  # noqa: TRY004 — ValueError contract
                    "l2_lambda grid value must be a finite positive "
                    f"real other than 1.0, got {raw_value!r}"
                )
            value = float(raw_value)
            if (
                not math.isfinite(value)
                or value <= 0.0
                or value == 1.0
            ):
                raise ValueError(
                    "l2_lambda grid value must be a finite positive "
                    f"real other than 1.0, got {raw_value!r}"
                )
            seen_names.add(name)
            validated.append((name, value))
        entries = [base]
        for name, value in validated:
            spec = ConfigSpec(
                name=name,
                family="l2_lambda",
                label=name,
                half_life_days=None,
                season_policy=None,
                l2_lambda=value,
            )
            specs[name] = spec
            entries.append(spec)
        family_entries["l2_lambda"] = entries
    return specs, family_entries


def truncate_tables(
    tables: Sequence[pd.DataFrame],
    tune_end: str = TUNE_END,
) -> tuple[tuple[pd.DataFrame, ...], dict]:
    """Truncate all five tables to matches dated before ``tune_end``.

    Keeps every match dated strictly before ``tune_end`` and filters
    maps, labels, player_map_stats and veto_actions to those match ids,
    before any feature, label row or window is built. Asserts that the
    maximum date implied by every truncated table is earlier than the
    cutoff.

    Args:
        tables: The ``(matches, maps, labels, player_map_stats,
            veto_actions)`` 5-tuple from ``load_tables``.
        tune_end: Exclusive cutoff date string (ISO-8601); rows dated
            on or after it are dropped.

    Returns:
        A ``(truncated_tables, counts)`` tuple: the truncated 5-tuple
        (index reset) and a dict with ``before`` and ``after`` row
        counts per table name.

    Raises:
        ValueError: If ``tune_end`` is invalid; if a non-match table
            names a match absent from the truncated matches table; or
            if any truncated table's maximum implied date is not
            earlier than ``tune_end``.
        KeyError: If a table lacks ``match_id`` or ``matches`` lacks
            ``date``.
    """
    if len(tables) != 5:
        raise ValueError(
            "tables must be (matches, maps, labels, pms, veto)"
        )
    matches, maps, labels, pms, veto = tables
    parsed = asof.parse_date_column(matches[asof.DATE_COL])
    cutoff = asof.parse_query_date(tune_end)
    keep = (parsed < cutoff).to_numpy(dtype=bool)
    kept_matches = matches.loc[keep].reset_index(drop=True)
    kept_ids = set(kept_matches[asof.MATCH_ID_COL].tolist())

    def _filter(frame: pd.DataFrame) -> pd.DataFrame:
        """Filter one non-match table to the kept match ids.

        Args:
            frame: The table to filter.

        Returns:
            The filtered frame with a reset index.

        Raises:
            KeyError: If the frame lacks ``match_id``.
        """
        return frame.loc[
            frame[asof.MATCH_ID_COL].isin(kept_ids)
        ].reset_index(drop=True)

    filtered = (_filter(maps), _filter(labels), _filter(pms), _filter(veto))
    truncated = (kept_matches, *filtered)
    counts = {
        "before": {
            name: len(frame)
            for name, frame in zip(TABLE_NAMES, tables)
        },
        "after": {
            name: len(frame)
            for name, frame in zip(TABLE_NAMES, truncated)
        },
    }
    _assert_all_before_cutoff(truncated, cutoff, tune_end)
    return truncated, counts


def _assert_all_before_cutoff(
    tables: Sequence[pd.DataFrame],
    cutoff: pd.Timestamp,
    tune_end: str,
) -> None:
    """Assert every truncated table has max date before ``cutoff``.

    Args:
        tables: The truncated 5-tuple of tables.
        cutoff: The parsed exclusive cutoff timestamp.
        tune_end: The original cutoff string for error messages.

    Returns:
        Nothing.

    Raises:
        ValueError: If ``matches`` has a date at or after ``cutoff``,
            if a non-match table names a match absent from ``matches``,
            or if its maximum mapped match date is not before ``cutoff``.
    """
    matches, maps, labels, pms, veto = tables
    parsed_matches = asof.parse_date_column(matches[asof.DATE_COL])
    if len(parsed_matches) > 0 and parsed_matches.max() >= cutoff:
        raise ValueError(
            "truncated matches still contain a date at or after "
            f"{tune_end!r}"
        )
    date_by_match = dict(
        zip(
            matches[asof.MATCH_ID_COL].tolist(),
            parsed_matches.tolist(),
        )
    )
    for name, frame in zip(
        TABLE_NAMES[1:], (maps, labels, pms, veto)
    ):
        if len(frame) == 0:
            continue
        mapped = frame[asof.MATCH_ID_COL].map(date_by_match)
        if bool(mapped.isna().any()):
            raise ValueError(
                f"truncated {name} references a match_id absent from "
                "the truncated matches table"
            )
        if max(mapped.tolist()) >= cutoff:
            raise ValueError(
                f"truncated {name} has a row at or after {tune_end!r}"
            )


def _apply_first_blood_exclusion(
    maps_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    pms_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict]]:
    """Drop maps with null first-blood rows when those columns exist.

    Args:
        maps_df: The truncated maps table.
        labels_df: The truncated labels table.
        pms_df: The truncated player_map_stats table.

    Returns:
        A ``(maps, labels, pms, excluded_maps)`` tuple with the bad maps
        removed and the excluded list recorded (empty when the first-blood
        columns are absent or no nulls exist).

    Raises:
        Nothing (the helper's own KeyError/ValueError propagate).
    """
    if "first_kills" not in pms_df.columns or (
        "first_deaths" not in pms_df.columns
    ):
        return maps_df, labels_df, pms_df, []
    return _exclude_maps_with_null_first_blood(
        maps_df, labels_df, pms_df
    )


def _protocol_fingerprint(
    windows: Sequence[region_splits.EvalWindow],
    refit_days: int,
    git_head: str,
    form_name: str,
    half_life_grid: Sequence[float],
    elo_policy_grid: Sequence[tuple[str, SeasonPolicy]],
    tune_end: str,
    runtime_guard_enabled: bool = True,
    inputs_sha256: Mapping[str, str] | None = None,
    map_scope_grid: Sequence[tuple[str, MapScopePolicy]] = (
        MAP_SCOPE_GRID
    ),
    roster_churn_grid: Sequence[tuple[str, float]] = (
        ROSTER_CHURN_GRID
    ),
    identity_overrides_sha256: str | None = None,
    churn_elo_grid: Sequence[tuple[str, float]] = (
        CHURN_ELO_GRID
    ),
    roster_churn_report_sha256: str | None = None,
    player_continuity_grid: Sequence[tuple[str, str]] = (
        PLAYER_CONTINUITY_GRID
    ),
    record_detail: bool = False,
) -> dict:
    """Build the checkpoint protocol fingerprint.

    Covers the grids, ``TUNE_END``, windows, ``refit_days``, form name,
    git HEAD, the runtime-guard switch and the input file hashes:
    exactly the protocol inputs that invalidate a cached per-config
    loss checkpoint.

    Args:
        windows: The evaluation windows for this refit_days.
        refit_days: The window length in days.
        git_head: The git HEAD hash/string.
        form_name: The model form name.
        half_life_grid: The half-life grid.
        elo_policy_grid: The Elo policy grid.
        tune_end: The tuning cutoff date string.
        runtime_guard_enabled: Whether the runtime guard may switch the
            window length; ``False`` records that refit is pinned.
        inputs_sha256: Optional mapping of input path to its sha256
            hex digest, recorded as given (``None`` when unknown).
        map_scope_grid: The map-scope candidate grid, recorded as a
            list of ``name``/``scope``/``discount`` dicts.
        roster_churn_grid: The roster-churn candidate grid, recorded as
            a list of ``name``/``half_life_days`` dicts.
        identity_overrides_sha256: The sha256 hex digest of the
            identity-overrides file, or ``None``.
        churn_elo_grid: The churn-Elo candidate grid, recorded as a
            list of ``name``/``rho`` dicts.
        roster_churn_report_sha256: The sha256 hex digest of the task
            152 report, or ``None``.
        player_continuity_grid: The player-continuity candidate grid,
            recorded as a list of ``name``/``scope``/
            ``roster_source`` dicts.
        record_detail: Whether the run records per-row probabilities
            and window detail in its checkpoints; when true the
            fingerprint gains ``"record_detail": true``.

    Returns:
        A JSON-serialisable plain dict fingerprint.

    Raises:
        Nothing.
    """
    fingerprint = {
        "half_life_grid": [
            _half_life_label(value) for value in half_life_grid
        ],
        "elo_policy_grid": [
            {
                "name": str(name),
                "policy": _season_policy_dict(policy),
            }
            for name, policy in elo_policy_grid
        ],
        "map_scope_grid": _map_scope_grid_list(map_scope_grid),
        "roster_churn_grid": _roster_churn_grid_list(
            roster_churn_grid
        ),
        "churn_elo_grid": _churn_elo_grid_list(churn_elo_grid),
        "identity_overrides_sha256": (
            None
            if identity_overrides_sha256 is None
            else str(identity_overrides_sha256)
        ),
        "roster_churn_report_sha256": (
            None
            if roster_churn_report_sha256 is None
            else str(roster_churn_report_sha256)
        ),
        "player_continuity_grid": _player_continuity_grid_list(
            player_continuity_grid
        ),
        "tune_end": tune_end,
        "windows": [
            {
                "index": int(window.index),
                "start": window.start.strftime("%Y-%m-%d"),
                "end": window.end.strftime("%Y-%m-%d"),
            }
            for window in windows
        ],
        "refit_days": int(refit_days),
        "runtime_guard_enabled": bool(runtime_guard_enabled),
        "form_name": form_name,
        "git_head": git_head,
        "inputs_sha256": (
            None
            if inputs_sha256 is None
            else {
                str(key): str(value)
                for key, value in sorted(inputs_sha256.items())
            }
        ),
    }
    if record_detail:
        fingerprint["record_detail"] = True
    return fingerprint


def _v_row_keys(frame: pd.DataFrame) -> list[tuple]:
    """Return the canonical ``(match_id, map_index)`` alignment keys.

    Args:
        frame: A row table with ``match_id`` and ``map_index``.

    Returns:
        A list of ``(match_id, int(map_index))`` tuples in row order.

    Raises:
        KeyError: If either column is missing.
    """
    match_ids = _sanitize_json(frame["match_id"].tolist())
    map_indices = [
        int(value)
        for value in frame["map_index"].to_numpy(dtype=int).tolist()
    ]
    return list(zip(match_ids, map_indices))


def _assert_same_v_rows(
    reference: Sequence[tuple], candidate: Sequence[tuple], label: str
) -> None:
    """Assert two configs scored the identical V row set.

    Args:
        reference: The reference ``(match_id, map_index)`` key list.
        candidate: The candidate key list to compare.
        label: The candidate config name for the error message.

    Returns:
        Nothing.

    Raises:
        ValueError: If the key lists differ (length or any entry).
    """
    if len(reference) != len(candidate):
        raise ValueError(
            f"config {label!r} scored {len(candidate)} V rows but the "
            f"reference has {len(reference)}"
        )
    for index, (ref_key, cand_key) in enumerate(
        zip(reference, candidate)
    ):
        if tuple(ref_key) != tuple(cand_key):
            raise ValueError(
                f"config {label!r} V key at position {index} differs: "
                f"{cand_key!r} != {ref_key!r}"
            )


def _first_n_mask(eval_rows: pd.DataFrame) -> np.ndarray:
    """Mark rows where either side is in its first N maps of its season.

    Counts maps per team per calendar-year season in chronological
    ``(date, match_id, map_index)`` order; a row is true when at least
    one side's map number in that season is at most
    :data:`FIRST_N_MAPS`.

    Args:
        eval_rows: The validation rows (needs ``team1_id``,
            ``team2_id``, ``match_id``, ``map_index`` and ``date``).

    Returns:
        A boolean numpy array aligned to ``eval_rows``.

    Raises:
        KeyError: If a required column is missing.
        ValueError: If a date is null/unparseable (propagated from
            ``utils.asof.parse_date_column``).
    """
    n_rows = len(eval_rows)
    mask = np.zeros(n_rows, dtype=bool)
    if n_rows == 0:
        return mask
    parsed = asof.parse_date_column(eval_rows["date"])
    seasons = parsed.dt.year.to_numpy(dtype=int)
    sort_frame = pd.DataFrame(
        {
            "date": parsed.to_numpy(),
            "match_id": eval_rows["match_id"].to_numpy(),
            "map_index": eval_rows["map_index"].to_numpy(),
            "position": np.arange(n_rows),
        }
    )
    order = sort_frame.sort_values(
        ["date", "match_id", "map_index"], kind="stable"
    )["position"].to_numpy()
    team1_values = eval_rows["team1_id"].to_numpy()
    team2_values = eval_rows["team2_id"].to_numpy()
    counts: dict[tuple, int] = {}
    for position in order:
        season = int(seasons[position])
        team1 = team1_values[position]
        team2 = team2_values[position]
        key1 = (team1, season)
        key2 = (team2, season)
        count1 = counts.get(key1, 0) + 1
        count2 = counts.get(key2, 0) + 1
        counts[key1] = count1
        counts[key2] = count2
        if count1 <= FIRST_N_MAPS or count2 <= FIRST_N_MAPS:
            mask[position] = True
    return mask


def _season_cutoff(year: int) -> str:
    """Return the pre-registered early-season cutoff for a season.

    Args:
        year: Calendar year of the season.

    Returns:
        The exclusive cutoff date string from
        :data:`EARLY_SEASON_CUTOFFS`.

    Raises:
        ValueError: If ``year`` has no pre-registered cutoff.
    """
    if int(year) not in EARLY_SEASON_CUTOFFS:
        raise ValueError(
            f"no early-season cutoff for season {int(year)}; "
            "pre-registered cutoffs cover "
            f"{sorted(EARLY_SEASON_CUTOFFS)}"
        )
    return EARLY_SEASON_CUTOFFS[int(year)]


def _scored_years(eval_rows: pd.DataFrame) -> list[int]:
    """Return the sorted calendar years present in the validation rows.

    Args:
        eval_rows: The validation rows (needs a ``date`` column).

    Returns:
        A sorted list of unique calendar years in ``eval_rows`` (empty
        when there are no rows).

    Raises:
        KeyError: If ``date`` is missing.
        ValueError: If a date is unparseable (propagated from
            ``utils.asof.parse_date_column``).
    """
    parsed = asof.parse_date_column(eval_rows["date"])
    if len(parsed) == 0:
        return []
    return sorted({int(value) for value in parsed.dt.year.tolist()})


def _subset_offsets(years: Sequence[int]) -> dict[str, int]:
    """Return the bootstrap seed offset for every dynamic subset name.

    The four fixed subsets come first (``all`` 0, ``early_season`` 1,
    ``rest_season`` 2, ``first_n`` 3); the i-th scored year in
    ascending order gets ``season_<Y>`` = ``4 + 2i`` and ``early_<Y>``
    = ``5 + 2i``.

    Args:
        years: Calendar years present in the validation rows.

    Returns:
        A dict mapping subset name to integer seed offset, in report
        order.

    Raises:
        Nothing.
    """
    offsets = {
        "all": 0,
        "early_season": 1,
        "rest_season": 2,
        "first_n": 3,
    }
    year_list = sorted({int(year) for year in years})
    for index, year in enumerate(year_list):
        offsets[f"season_{year}"] = 4 + 2 * index
        offsets[f"early_{year}"] = 5 + 2 * index
    return offsets


def _subset_masks(eval_rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return the boolean masks for every dynamic report subset.

    Subsets: ``all`` (every V row), ``early_season`` (each row dated
    before its own calendar season's cutoff in
    :data:`EARLY_SEASON_CUTOFFS`), ``rest_season`` (the complement),
    ``first_n`` (either side within its own first :data:`FIRST_N_MAPS`
    maps of the season), then for each calendar year present in V in
    ascending order ``season_<Y>`` (rows dated in year Y) and
    ``early_<Y>`` (rows dated in year Y and before its cutoff).

    Args:
        eval_rows: The validation rows.

    Returns:
        An insertion-ordered dict mapping each subset name to a
        boolean numpy array aligned to ``eval_rows``.

    Raises:
        KeyError: If a required column is missing.
        ValueError: If a date is unparseable (propagated) or a scored
            season has no pre-registered cutoff.
    """
    n_rows = len(eval_rows)
    parsed = asof.parse_date_column(eval_rows["date"])
    years_arr = parsed.dt.year.to_numpy(dtype=int)
    years = _scored_years(eval_rows)
    cutoffs = {
        year: asof.parse_query_date(_season_cutoff(year))
        for year in years
    }
    dated = parsed
    early = np.zeros(n_rows, dtype=bool)
    per_year: dict[int, np.ndarray] = {}
    for year in years:
        year_mask = years_arr == int(year)
        year_early = year_mask & (
            dated < cutoffs[year]
        ).to_numpy(dtype=bool)
        per_year[year] = year_early
        early |= year_early
    masks: dict[str, np.ndarray] = {
        "all": np.ones(n_rows, dtype=bool),
        "early_season": early,
        "rest_season": ~early,
        "first_n": _first_n_mask(eval_rows),
    }
    for year in years:
        masks[f"season_{year}"] = years_arr == int(year)
        masks[f"early_{year}"] = per_year[year]
    return masks


def _subset_descriptions(years: Sequence[int]) -> dict[str, str]:
    """Return human-readable descriptions for the dynamic subsets.

    Args:
        years: Calendar years present in the validation rows.

    Returns:
        An insertion-ordered dict mapping each subset name (same keys
        and order as :func:`_subset_offsets`) to a one-line
        description for the report protocol block.

    Raises:
        ValueError: If a year has no pre-registered cutoff.
    """
    year_list = sorted({int(year) for year in years})
    cutoff_list = ", ".join(
        f"{year} < {_season_cutoff(year)}" for year in year_list
    )
    descriptions = {
        "all": "every V row",
        "early_season": (
            "map date before its own season's early cutoff "
            f"({cutoff_list if cutoff_list else 'no scored seasons'})"
        ),
        "rest_season": "complement of early_season within V",
        "first_n": (
            f"either side within its first {FIRST_N_MAPS} maps "
            "of its season"
        ),
    }
    for year in year_list:
        cutoff = _season_cutoff(year)
        descriptions[f"season_{year}"] = f"map dated in {year}"
        descriptions[f"early_{year}"] = (
            f"map dated in {year} and before {cutoff}"
        )
    return descriptions


def _standard_error(bootstrap: Mapping[str, object]) -> float:
    """Return the SE implied by a paired-bootstrap 95% CI.

    Args:
        bootstrap: A ``paired_bootstrap_delta`` result dict carrying
            finite ``ci95_low`` and ``ci95_high``.

    Returns:
        ``(ci95_high - ci95_low) / (2 * 1.959964)`` as a ``float``.

    Raises:
        ValueError: If either bound is missing, None or non-finite.
    """
    for key in ("ci95_low", "ci95_high"):
        value = bootstrap.get(key)
        if (
            value is None
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(
                f"bootstrap {key} is not a finite number: {value!r}"
            )
    return (
        float(bootstrap["ci95_high"])
        - float(bootstrap["ci95_low"])
    ) / (2.0 * Z_975)


def _tie_key(entry: Mapping[str, object], family: str) -> tuple:
    """Return the deterministic tie-break sort key for one curve entry.

    Args:
        entry: A curve entry with ``config``, ``label`` and ``params``.
        family: ``"half_life"``, ``"elo_season"``, ``"map_scope"``,
            ``"roster_churn"``, ``"churn_elo"``, ``"player_continuity"``
            or ``"l2_lambda"``.

    Returns:
        A tuple ordered so the preferred candidate sorts first: for
        half-life the longer half-life wins (BASE is ``inf``); for Elo,
        BASE then regress then boost, with smaller magnitude first; for
        map_scope, BASE then ``stint`` before ``era`` and then larger
        discount first; for roster_churn, BASE then the longer
        half-life first; for player_continuity, BASE then
        ``pc_young`` then ``pc_all``; for l2_lambda, BASE then the
        larger lambda.

    Raises:
        ValueError: If ``family`` or the map scope is unknown.
        KeyError: If a map_scope candidate's ``params.map_scope_policy``
            lacks ``discount``.
    """
    if family == "half_life":
        label = entry["label"]
        length = (
            math.inf
            if label == "inf"
            else float(entry["params"]["half_life_days"])
        )
        return (-length,)
    if family == "map_scope":
        if entry["config"] == "base":
            return (0, 0.0)
        policy = entry["params"].get("map_scope_policy") or {}
        scope = policy.get("scope")
        if scope not in ("stint", "era"):
            raise ValueError(f"unknown map scope {scope!r}")
        discount = float(policy["discount"])
        if scope == "stint":
            return (1, -discount)
        return (2, -discount)
    if family == "roster_churn":
        if entry["config"] == "base":
            return (0, 0.0)
        policy = entry["params"].get("roster_churn_policy") or {}
        raw = policy.get("half_life_days")
        half_life = math.inf if raw == "inf" else float(raw)
        return (1, -half_life)
    if family == "churn_elo":
        if entry["config"] == "base":
            return (0, 0.0)
        policy = entry["params"].get("churn_elo_policy") or {}
        return (1, float(policy.get("rho", 0.0)))
    if family == "player_continuity":
        if entry["config"] == "base":
            return (0, 0)
        policy = (
            entry["params"].get("player_continuity_policy") or {}
        )
        scope = policy.get("scope")
        if scope == "young":
            return (1, 0)
        if scope == "all":
            return (1, 1)
        raise ValueError(
            f"unknown player-continuity scope {scope!r}"
        )
    if family == "l2_lambda":
        if entry["config"] == "base":
            return (0, 0.0)
        return (
            1,
            -float(entry["params"]["l2_lambda"]),
        )
    if family != "elo_season":
        raise ValueError(f"unknown family {family!r}")
    if entry["config"] == "base":
        return (0, 0.0, 0)
    policy = entry["params"].get("season_policy") or {}
    regress = float(policy.get("regress_fraction", 0.0))
    boost_maps = int(policy.get("boost_maps", 0))
    multiplier = float(policy.get("boost_k_multiplier", 1.0))
    if boost_maps == 0:
        return (1, regress, 0)
    return (2, multiplier, boost_maps)


def decide_family_choice(
    curve: Sequence[Mapping[str, object]], family: str
) -> dict:
    """Apply the pre-registered one-SE selection rule to one family.

    Args:
        curve: Ordered curve entries, each with ``config``, ``label``,
            ``params``, ``point_loss`` and a ``delta`` bootstrap dict
            (candidate minus BASE on the primary metric).
        family: A family name from :data:`KNOWN_FAMILIES`.

    Returns:
        A dict with ``raw_argmin`` (``config``/``label``/``point_loss``),
        ``chosen`` (``config``/``label``/``supported_by_cv``/``note``)
        and ``rule`` (the rule numbers: ``delta_point``, ``se``,
        ``neg_delta_point``, ``threshold_met``, ``tie_tolerance`` and
        the formula string).

    Raises:
        ValueError: If ``curve`` is empty, has no BASE entry, misses a
            required field, or has a non-finite delta/CI.
    """
    entries = list(curve)
    if not entries:
        raise ValueError("family curve is empty")
    base_entries = [
        entry for entry in entries if entry["config"] == "base"
    ]
    if len(base_entries) != 1:
        raise ValueError("family curve must contain exactly one BASE")
    for entry in entries:
        for key in ("config", "label", "params", "point_loss", "delta"):
            if key not in entry:
                raise ValueError(f"curve entry missing {key!r}")
    min_loss = min(float(entry["point_loss"]) for entry in entries)
    eligible = [
        entry
        for entry in entries
        if float(entry["point_loss"]) <= min_loss + TIE_TOLERANCE
    ]
    raw = min(eligible, key=lambda entry: _tie_key(entry, family))
    delta = raw["delta"]
    delta_point = float(delta["point"])
    se = _standard_error(delta)
    neg_delta_point = -delta_point
    threshold_met = (
        raw["config"] != "base" and neg_delta_point > se
    )
    if threshold_met:
        chosen_config = raw["config"]
        chosen_label = raw["label"]
        supported = True
        note = "selected"
    else:
        chosen_entry = base_entries[0]
        chosen_config = "base"
        chosen_label = chosen_entry["label"]
        supported = False
        note = "not supported by CV"
    return {
        "raw_argmin": {
            "config": raw["config"],
            "label": raw["label"],
            "point_loss": float(raw["point_loss"]),
        },
        "chosen": {
            "config": chosen_config,
            "label": chosen_label,
            "supported_by_cv": bool(supported),
            "note": note,
        },
        "rule": {
            "metric": PRIMARY_METRIC,
            "kind": PRIMARY_KIND,
            "delta_point": delta_point,
            "se": se,
            "neg_delta_point": neg_delta_point,
            "threshold_met": bool(threshold_met),
            "tie_tolerance": TIE_TOLERANCE,
            "formula": (
                "chosen = raw_argmin iff raw_argmin != BASE and "
                "-delta_point > SE; otherwise BASE"
            ),
        },
    }


def _checkpoint_path(
    checkpoint_dir: Path, config_name: str
) -> Path:
    """Return the checkpoint file path for one config.

    Args:
        checkpoint_dir: The checkpoint directory.
        config_name: The config name (file stem).

    Returns:
        ``checkpoint_dir / f"{config_name}.json"``.

    Raises:
        Nothing.
    """
    return Path(checkpoint_dir) / f"{config_name}.json"


def _load_checkpoint(path: Path) -> dict | None:
    """Load a checkpoint JSON file if it exists.

    Args:
        path: The checkpoint file path.

    Returns:
        The parsed dict, or ``None`` when the file does not exist.

    Raises:
        ValueError: If the file exists but is not valid JSON
            (propagated from ``json.loads``).
    """
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _write_checkpoint(path: Path, payload: dict) -> None:
    """Write one checkpoint atomically as sorted JSON.

    Args:
        path: The checkpoint file path.
        payload: The checkpoint dict (sanitised before writing).

    Returns:
        Nothing.

    Raises:
        OSError: If the directory cannot be created or the write fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    safe = _sanitize_json(payload)
    temp_path.write_text(
        json.dumps(safe, indent=2, sort_keys=True) + "\n"
    )
    temp_path.replace(path)


def _checkpoint_matches(checkpoint: dict | None, fingerprint: dict) -> bool:
    """Return whether a loaded checkpoint matches a protocol fingerprint.

    Args:
        checkpoint: The loaded checkpoint dict or ``None``.
        fingerprint: The current protocol fingerprint dict.

    Returns:
        ``True`` only when the checkpoint exists and its recorded
        ``fingerprint`` equals ``fingerprint``.

    Raises:
        Nothing.
    """
    if checkpoint is None:
        return False
    return checkpoint.get("fingerprint") == fingerprint


def _evaluate_config(
    spec: ConfigSpec,
    *,
    form_name: str,
    form: object,
    matches_df: pd.DataFrame,
    maps_df: pd.DataFrame,
    pms_df: pd.DataFrame,
    played_rows: pd.DataFrame,
    match_dates: pd.DataFrame,
    windows: Sequence[region_splits.EvalWindow],
    eval_rows: pd.DataFrame,
    fingerprint: dict,
    X: np.ndarray | None = None,
    feature_seconds: float = 0.0,
    record_detail: bool = False,
) -> tuple[dict, np.ndarray]:
    """Run one config's rolling evaluation and build its checkpoint.

    Args:
        spec: The config spec to evaluate.
        form_name: The model form name.
        form: The ``ModelFormSpec`` object.
        matches_df: The truncated matches table.
        maps_df: The truncated maps table.
        pms_df: The truncated player_map_stats table.
        played_rows: The played feature rows.
        match_dates: The matches table with only ``match_id``/``date``.
        windows: The evaluation windows.
        eval_rows: The canonical validation rows V.
        fingerprint: The protocol fingerprint recorded in the checkpoint.
        X: Optional precomputed design matrix (shared by the half-life
            family); when ``None`` the config's feature_fn builds it.
        feature_seconds: Extra feature-build time already spent outside
            this call (for the baseline shared matrix).
        record_detail: Whether to record per-row probabilities,
            outcomes, dates and per-window detail in the checkpoint
            (M56 opt-in); when false the checkpoint key set is
            unchanged.

    Returns:
        A ``(checkpoint, X_used)`` tuple: the checkpoint dict (also
        returned for writing) and the design matrix used.

    Raises:
        ValueError: If the config's V row keys differ from ``eval_rows``
            or a feature/fit step fails (propagated).
        KeyError: If a required column is missing (propagated).
    """
    start = time.perf_counter()
    config_kwargs: dict[str, object] = {}
    if spec.map_scope_policy is not None:
        config_kwargs["map_scope_policy"] = spec.map_scope_policy
    if spec.roster_churn_policy is not None:
        config_kwargs["roster_churn_policy"] = (
            spec.roster_churn_policy
        )
    if spec.churn_elo_policy is not None:
        config_kwargs["churn_elo_policy"] = (
            spec.churn_elo_policy
        )
    if spec.player_continuity_policy is not None:
        config_kwargs["player_continuity_policy"] = (
            spec.player_continuity_policy
        )
    config = make_model_form_config(
        form_name,
        form,
        matches_df,
        maps_df,
        pms_df,
        season_policy=spec.season_policy,
        half_life_days=spec.half_life_days,
        **config_kwargs,
    )
    if spec.l2_lambda is not None:
        l2_value = float(spec.l2_lambda)
        config = dataclasses.replace(
            config,
            l2_lambda=l2_value,
            meta={**config.meta, "l2_lambda": l2_value},
        )
    pre_feature_seconds = float(feature_seconds)
    built_feature_seconds = 0.0
    X_used = X
    if X_used is None:
        feature_start = time.perf_counter()
        X_used = config.feature_fn(played_rows)
        built_feature_seconds = time.perf_counter() - feature_start
    run = region_splits.run_rolling_evaluation(
        played_rows, match_dates, windows, config, X=X_used
    )
    merged = _align_map_predictions(run["predictions"], eval_rows)
    expected_keys = _v_row_keys(eval_rows)
    got_keys = _v_row_keys(merged)
    _assert_same_v_rows(expected_keys, got_keys, spec.name)
    y_values = merged["outcome_ordinal"].to_numpy(dtype=int)
    losses: dict[str, dict[str, list[float]]] = {}
    for kind, prefix in (("ordinal", "ord"), ("temperature", "tmp")):
        probs = merged[
            [f"{prefix}_p{i}" for i in range(4)]
        ].to_numpy(dtype=float)
        row_losses = region_splits.map_row_losses(probs, y_values)
        losses[kind] = {
            metric: [
                float(value)
                for value in row_losses[metric].tolist()
            ]
            for metric in METRICS
        }
    window_values = merged["window_index"].to_numpy(dtype=int)
    checkpoint = {
        "config": spec.name,
        "family": spec.family,
        "label": spec.label,
        "params": _params_dict(spec),
        "fingerprint": fingerprint,
        "runtime_seconds": float(
            pre_feature_seconds + (time.perf_counter() - start)
        ),
        "feature_seconds": float(
            pre_feature_seconds + built_feature_seconds
        ),
        "match_ids": _sanitize_json(merged["match_id"].tolist()),
        "map_indices": [
            int(value)
            for value in merged["map_index"]
            .to_numpy(dtype=int)
            .tolist()
        ],
        "window_indices": [
            int(value) for value in window_values.tolist()
        ],
        "losses": losses,
    }
    if record_detail:
        dates_source = (
            merged["date"]
            if "date" in merged.columns
            else eval_rows["date"]
        )
        checkpoint["probs"] = {
            "ordinal": [
                [
                    float(value)
                    for value in row
                ]
                for row in merged[
                    [f"ord_p{i}" for i in range(4)]
                ]
                .to_numpy(dtype=float)
                .tolist()
            ],
            "temperature": [
                [
                    float(value)
                    for value in row
                ]
                for row in merged[
                    [f"tmp_p{i}" for i in range(4)]
                ]
                .to_numpy(dtype=float)
                .tolist()
            ],
        }
        checkpoint["outcome_ordinal"] = [
            int(value) for value in y_values.tolist()
        ]
        checkpoint["dates"] = [
            str(value) for value in dates_source.tolist()
        ]
        checkpoint["window_detail"] = [
            {
                "index": int(window_entry["index"]),
                "temperature": float(
                    window_entry["temperature"]
                ),
                "n_train_maps": int(
                    window_entry["n_train_maps"]
                ),
                "converged": bool(window_entry["converged"]),
                "coefficients": dict(
                    window_entry["coefficients"]
                ),
            }
            for window_entry in run["windows"]
        ]
    return checkpoint, X_used


def _ensure_checkpoint(
    spec: ConfigSpec,
    *,
    checkpoint_dir: Path,
    fingerprint: dict,
    record_detail: bool = False,
    **kwargs,
) -> tuple[dict, np.ndarray | None]:
    """Load a matching checkpoint or evaluate and write the config.

    Args:
        spec: The config spec.
        checkpoint_dir: The checkpoint directory.
        fingerprint: The current protocol fingerprint.
        record_detail: Whether to record per-row probabilities and
            window detail (M56 opt-in), forwarded to
            :func:`_evaluate_config`.
        **kwargs: Forwarded to :func:`_evaluate_config` (excluding the
            checkpoint-specific args).

    Returns:
        A ``(checkpoint, X_used)`` tuple; ``X_used`` is ``None`` when
        the config was skipped from a matching checkpoint.

    Raises:
        ValueError: If evaluation fails (propagated from
            :func:`_evaluate_config`).
        OSError: If the checkpoint cannot be written.
    """
    path = _checkpoint_path(checkpoint_dir, spec.name)
    existing = _load_checkpoint(path)
    if _checkpoint_matches(existing, fingerprint):
        logger.info("skip %s (checkpoint fingerprint match)", spec.name)
        return existing, None
    logger.info("run %s", spec.name)
    checkpoint, X_used = _evaluate_config(
        spec,
        fingerprint=fingerprint,
        record_detail=record_detail,
        **kwargs,
    )
    _write_checkpoint(path, checkpoint)
    logger.info(
        "%s done in %.1fs (feature %.1fs)",
        spec.name,
        float(checkpoint["runtime_seconds"]),
        float(checkpoint["feature_seconds"]),
    )
    return checkpoint, X_used


def _checkpoint_keys(checkpoint: Mapping[str, object]) -> list[tuple]:
    """Extract the aligned V row keys from one checkpoint.

    Args:
        checkpoint: A loaded/created checkpoint dict.

    Returns:
        A list of ``(match_id, map_index)`` tuples in V row order.

    Raises:
        KeyError: If ``match_ids`` or ``map_indices`` is missing.
    """
    return list(
        zip(
            checkpoint["match_ids"],
            [int(value) for value in checkpoint["map_indices"]],
        )
    )


def _window_curve(
    checkpoint: Mapping[str, object],
    windows: Sequence[region_splits.EvalWindow],
) -> list[dict]:
    """Compute the per-window mean temperature log-loss curve.

    Args:
        checkpoint: The config checkpoint (primary losses and
            ``window_indices``).
        windows: The evaluation windows in index order.

    Returns:
        A list of dicts (one per window) with ``window_index``,
        ``start``, ``end``, ``n_rows`` and ``map_log_loss`` (``None``
        when the window has no rows).

    Raises:
        KeyError: If the checkpoint lacks the needed loss/key fields.
    """
    losses = np.asarray(
        checkpoint["losses"][PRIMARY_KIND][PRIMARY_METRIC],
        dtype=float,
    )
    window_indices = np.asarray(
        checkpoint["window_indices"], dtype=int
    )
    curve = []
    for window in windows:
        mask = window_indices == int(window.index)
        n_rows = int(mask.sum())
        curve.append(
            {
                "window_index": int(window.index),
                "start": window.start.strftime("%Y-%m-%d"),
                "end": window.end.strftime("%Y-%m-%d"),
                "n_rows": n_rows,
                "map_log_loss": (
                    float(np.mean(losses[mask]))
                    if n_rows > 0
                    else None
                ),
            }
        )
    return curve


def _bootstrap_subset(
    losses_a: np.ndarray,
    losses_b: np.ndarray,
    inverse: np.ndarray,
    counts: np.ndarray,
    idx: np.ndarray,
) -> dict:
    """Wrap ``paired_bootstrap_delta`` and attach the SE field.

    Args:
        losses_a: Candidate per-row losses on the subset.
        losses_b: BASE per-row losses on the subset.
        inverse: Cluster inverse indices for the subset rows.
        counts: Per-cluster row counts.
        idx: The shared ``(draws, n_clusters)`` draw matrix.

    Returns:
        The ``paired_bootstrap_delta`` dict plus ``se`` computed from
        its 95% CI.

    Raises:
        ValueError: If the loss arrays are empty/misaligned or the CI
            bounds are non-finite (propagated).
    """
    result = region_splits.paired_bootstrap_delta(
        losses_a, losses_b, inverse, counts, idx
    )
    result["se"] = _standard_error(result)
    return result


def _config_metrics_report(
    checkpoint: Mapping[str, object],
    base_checkpoint: Mapping[str, object],
    subset_masks: Mapping[str, np.ndarray],
    draws_by_subset: Mapping[str, tuple | None],
    windows: Sequence[region_splits.EvalWindow],
) -> dict:
    """Build one config's metrics, deltas, curve and runtime block.

    Args:
        checkpoint: The config checkpoint.
        base_checkpoint: The BASE checkpoint.
        subset_masks: Subset masks aligned to V (insertion order sets
            the report order).
        draws_by_subset: Subset -> ``(inverse, counts, idx)`` or
            ``None`` for an empty subset.
        windows: The evaluation windows.

    Returns:
        A dict with ``params``, ``primary``, ``metrics``, ``subsets``,
        ``window_curve``, ``runtime_seconds`` and ``feature_seconds``.

    Raises:
        ValueError: If loss arrays are misaligned (propagated).
        KeyError: If a checkpoint field is missing.
    """
    metrics: dict[str, dict] = {}
    for subset in subset_masks:
        mask = subset_masks[subset]
        draw = draws_by_subset[subset]
        per_kind: dict[str, dict] = {}
        for kind in KINDS:
            per_metric: dict[str, dict] = {}
            for metric in METRICS:
                cand_all = np.asarray(
                    checkpoint["losses"][kind][metric], dtype=float
                )
                base_all = np.asarray(
                    base_checkpoint["losses"][kind][metric],
                    dtype=float,
                )
                n_rows = int(mask.sum())
                cand_mean = (
                    float(np.mean(cand_all[mask]))
                    if n_rows > 0
                    else None
                )
                base_mean = (
                    float(np.mean(base_all[mask]))
                    if n_rows > 0
                    else None
                )
                if n_rows == 0 or draw is None:
                    bootstrap = {
                        "point": None,
                        "mean": None,
                        "ci95_low": None,
                        "ci95_high": None,
                        "p_delta_lt_0": None,
                        "se": None,
                    }
                else:
                    inverse, counts, idx = draw
                    bootstrap = _bootstrap_subset(
                        cand_all[mask],
                        base_all[mask],
                        inverse,
                        counts,
                        idx,
                    )
                per_metric[metric] = {
                    "mean": cand_mean,
                    "base_mean": base_mean,
                    "delta_vs_base": bootstrap,
                }
            per_kind[kind] = per_metric
        metrics[subset] = {
            "n_rows": int(mask.sum()),
            "kinds": per_kind,
        }
    primary_boot = metrics["all"]["kinds"][PRIMARY_KIND][
        PRIMARY_METRIC
    ]
    return {
        "params": dict(checkpoint["params"]),
        "primary": {
            "kind": PRIMARY_KIND,
            "metric": PRIMARY_METRIC,
            "point": primary_boot["mean"],
            "delta_vs_base": primary_boot["delta_vs_base"],
        },
        "metrics": metrics,
        "window_curve": _window_curve(checkpoint, windows),
        "runtime_seconds": float(checkpoint["runtime_seconds"]),
        "feature_seconds": float(checkpoint["feature_seconds"]),
    }


def _player_continuity_strict_reading(
    strict_delta_point: float, chosen_delta_point: float
) -> str:
    """Apply the pre-registered 0.5 strict-roster reading rule.

    Args:
        strict_delta_point: Primary delta vs BASE of the chosen
            scope with ``roster_source="previous_match"``.
        chosen_delta_point: Primary delta vs BASE of the chosen
            own-match candidate.

    Returns:
        ``"own-match lineup does not drive the gain"`` when
        ``-strict_delta_point >= 0.5 * -chosen_delta_point``,
        else ``"gain depends on the own-match lineup; adoption
        must source the roster ex-ante"``.

    Raises:
        Nothing.
    """
    neg_strict = -float(strict_delta_point)
    neg_chosen = -float(chosen_delta_point)
    if neg_strict >= 0.5 * neg_chosen:
        return "own-match lineup does not drive the gain"
    return (
        "gain depends on the own-match lineup; adoption must "
        "source the roster ex-ante"
    )


def _family_report(
    family: str,
    entries: Sequence[ConfigSpec],
    config_reports: Mapping[str, dict],
) -> dict:
    """Build one family's curve and selection decision.

    Args:
        family: The family name.
        entries: Ordered family specs (BASE included).
        config_reports: Config name -> metrics report dict.

    Returns:
        A dict with ``family``, ``grid``, ``curve``, ``raw_argmin``,
        ``chosen`` and ``rule``.

    Raises:
        ValueError: If a config report is missing or selection fails
            (propagated from :func:`decide_family_choice`).
    """
    curve = []
    base_label = {
        "half_life": "inf",
        "elo_season": "elo_fixed",
        "map_scope": "lambda_1",
        "roster_churn": "roster_decay",
        "churn_elo": "no_churn_regression",
        "player_continuity": "team_form",
        "l2_lambda": "l2_1p0",
    }.get(family, "elo_fixed")
    for spec in entries:
        report = config_reports[spec.name]
        primary = report["primary"]
        label = spec.label
        if label is None:
            label = base_label
        curve.append(
            {
                "config": spec.name,
                "label": label,
                "params": report["params"],
                "point_loss": float(primary["point"]),
                "delta": dict(primary["delta_vs_base"]),
            }
        )
    decision = decide_family_choice(curve, family)
    return {
        "family": family,
        "grid": [
            {"config": entry["config"], "label": entry["label"]}
            for entry in curve
        ],
        "curve": curve,
        "raw_argmin": decision["raw_argmin"],
        "chosen": decision["chosen"],
        "rule": decision["rule"],
    }


def _draw_matrices(
    eval_rows: pd.DataFrame,
    masks: Mapping[str, np.ndarray],
    draws: int,
    seed: int,
) -> dict[str, tuple | None]:
    """Build the shared per-subset bootstrap draw matrices.

    Each subset gets one draw matrix reused by every candidate and
    every metric (common random numbers); each subset uses
    ``seed + _subset_offsets(years)[subset]``. Empty subsets get
    ``None``.

    Args:
        eval_rows: The validation rows (needs ``match_id`` and
            ``date``).
        masks: Subset name -> boolean mask aligned to ``eval_rows``.
        draws: Number of bootstrap draws.
        seed: The base RNG seed.

    Returns:
        A dict mapping each subset name to ``(inverse, counts, idx)``
        or ``None``.

    Raises:
        KeyError: If a non-empty subset name has no seed offset.
        ValueError: If ``draws`` is not positive, or a non-empty
            subset clustering fails (propagated).
    """
    if int(draws) < 1:
        raise ValueError(f"bootstrap_draws must be >= 1, got {draws}")
    match_ids = eval_rows["match_id"].to_numpy()
    offsets = _subset_offsets(_scored_years(eval_rows))
    out: dict[str, tuple | None] = {}
    for subset, mask in masks.items():
        if int(mask.sum()) == 0:
            out[subset] = None
            continue
        out[subset] = region_splits.make_cluster_draws(
            match_ids[mask],
            int(draws),
            int(seed) + int(offsets[subset]),
        )
    return out


def _guard_record(
    triggered: bool,
    initial_refit_days: int,
    final_refit_days: int,
    baseline_runtime_seconds: float | None,
    threshold_seconds: float,
    *,
    enabled: bool = True,
) -> dict:
    """Build the runtime-guard record stored in the report.

    Args:
        triggered: Whether the guard fired (must be ``False`` when
            ``enabled`` is ``False``).
        initial_refit_days: The initial window length (7).
        final_refit_days: The window length actually used (7 or 14).
        baseline_runtime_seconds: The baseline wall time that decided.
        threshold_seconds: The guard threshold in seconds.
        enabled: Whether the runtime guard ran at all; ``False`` means
            refit was pinned by the M43.5 amendment.

    Returns:
        A plain JSON-safe dict describing the guard decision, with
        ``enabled``, ``triggered``, the initial/final refit days, the
        baseline runtime, the threshold and the rule text.

    Raises:
        ValueError: If ``enabled`` is ``False`` but ``triggered`` is
            ``True``.
    """
    if not enabled and triggered:
        raise ValueError(
            "a disabled runtime guard cannot be triggered"
        )
    if enabled:
        rule = (
            "if baseline wall time > threshold_seconds then refit_days "
            "becomes the guarded value (14) for every config before any "
            "candidate is scored; uses runtime only, never loss"
        )
    else:
        rule = (
            "runtime guard disabled: refit_days is pinned at "
            f"{int(initial_refit_days)} by the M43.5 amendment so the "
            "folds stay unchanged"
        )
    return {
        "enabled": bool(enabled),
        "triggered": bool(triggered),
        "initial_refit_days": int(initial_refit_days),
        "final_refit_days": int(final_refit_days),
        "baseline_runtime_seconds": (
            None
            if baseline_runtime_seconds is None
            else float(baseline_runtime_seconds)
        ),
        "threshold_seconds": float(threshold_seconds),
        "rule": rule,
    }


def _winners_curse_caveat(
    candidate_counts: Mapping[str, int],
) -> str:
    """Build the computed winners-curse caveat from candidate counts.

    Args:
        candidate_counts: Family name -> number of non-BASE candidate
            configs compared in that family's curve.

    Returns:
        A caveat string naming each family with its candidate count
        (families sorted by name), followed by the tuned-hyperparameter
        and adoption-rule text.

    Raises:
        ValueError: If ``candidate_counts`` is empty.
    """
    if not candidate_counts:
        raise ValueError(
            "candidate_counts must be non-empty"
        )
    parts = ", ".join(
        f"{family} {int(candidate_counts[family])}"
        for family in sorted(candidate_counts)
    )
    return (
        f"Candidates compared against one SE per family: {parts}; "
        "a chosen value is a tuned hyperparameter, not an adoption "
        "decision. Adoption happens only through M45 plus the "
        "promotion gate."
    )


def _holdout_cost_caveat(
    scored_seasons: Sequence[int],
    warmup_seasons: Sequence[int],
) -> str:
    """Build the computed holdout-power caveat for the tuned policies.

    Args:
        scored_seasons: Calendar years present in the validation set
            V (the scored seasons).
        warmup_seasons: Calendar years with played rows dated before
            ``eval_start`` after truncation.

    Returns:
        A caveat string naming every ``s-1 -> s`` season boundary (for
        each scored season ``s`` whose previous year is in the data),
        the warm-up and scored season counts, and the low-power
        warning.

    Raises:
        Nothing.
    """
    scored = sorted({int(year) for year in scored_seasons})
    warmup = sorted({int(year) for year in warmup_seasons})
    data_years = set(scored) | set(warmup)
    boundaries = [
        year for year in scored if year - 1 in data_years
    ]
    if boundaries:
        boundary_text = ", ".join(
            f"{year - 1}->{year}" for year in boundaries
        )
        count_text = (
            "one season boundary"
            if len(boundaries) == 1
            else f"{len(boundaries)} season boundaries"
        )
        power = (
            "power is low"
            if len(boundaries) < 2
            else "power is still limited"
        )
    else:
        boundary_text = "none"
        count_text = "no season boundaries"
        power = "power is low"
    verb = "informs" if len(boundaries) == 1 else "inform"
    return (
        f"{count_text.capitalize()} ({boundary_text}) {verb} the "
        f"season-boundary effects tuned here over {len(scored)} "
        f"scored season(s) with {len(warmup)} warm-up season(s) "
        f"before eval_start, so {power} and 'not supported by CV' is "
        "a likely outcome."
    )


def _protocol_block(
    form_name: str,
    half_life_grid: Sequence[float],
    elo_policy_grid: Sequence[tuple[str, SeasonPolicy]],
    tune_end: str,
    eval_start: str,
    initial_refit_days: int,
    refit_days: int,
    guarded_refit_days: int,
    runtime_guard_seconds: float,
    runtime_guard_enabled: bool,
    bootstrap_draws: int,
    seed: int,
    subset_seed_offsets: Mapping[str, int],
    subset_descriptions: Mapping[str, str],
    map_scope_grid: Sequence[tuple[str, MapScopePolicy]] = (
        MAP_SCOPE_GRID
    ),
    roster_churn_grid: Sequence[tuple[str, float]] = (
        ROSTER_CHURN_GRID
    ),
    churn_elo_grid: Sequence[tuple[str, float]] = (
        CHURN_ELO_GRID
    ),
    player_continuity_grid: Sequence[tuple[str, str]] = (
        PLAYER_CONTINUITY_GRID
    ),
    l2_lambda_grid: Sequence[tuple[str, float]] | None = None,
) -> dict:
    """Build the report's protocol block with every pre-registered input.

    Args:
        form_name: The model form name.
        half_life_grid: The half-life grid.
        elo_policy_grid: The Elo policy grid.
        tune_end: The exclusive tuning cutoff string.
        eval_start: The first-window start string.
        initial_refit_days: The initial window length in days.
        refit_days: The final window length in days.
        guarded_refit_days: The guarded window length in days.
        runtime_guard_seconds: The guard runtime threshold in seconds.
        runtime_guard_enabled: Whether the runtime guard was active.
        bootstrap_draws: The bootstrap draw count.
        seed: The bootstrap base seed.
        subset_seed_offsets: Subset name -> bootstrap seed offset.
        subset_descriptions: Subset name -> one-line description.
        map_scope_grid: The map-scope candidate grid.
        roster_churn_grid: The roster-churn candidate grid.
        churn_elo_grid: The churn-Elo candidate grid.
        player_continuity_grid: The player-continuity candidate grid.
        l2_lambda_grid: Optional L2-lambda candidate grid; when not
            ``None`` the block gains ``l2_lambda_grid`` as a list of
            ``{"config", "l2_lambda"}`` dicts.

    Returns:
        A JSON-safe protocol dict.

    Raises:
        Nothing.
    """
    protocol = {
        "tune_end": tune_end,
        "eval_start": eval_start,
        "refit_days_default": int(initial_refit_days),
        "refit_days_guarded": int(guarded_refit_days),
        "refit_days_used": int(refit_days),
        "runtime_guard_seconds": float(runtime_guard_seconds),
        "runtime_guard_enabled": bool(runtime_guard_enabled),
        "form_name": form_name,
        "initial_ratings": None,
        "half_life_grid": [
            _half_life_label(value) for value in half_life_grid
        ],
        "elo_policy_grid": [
            {
                "name": str(name),
                "regress_fraction": float(
                    policy.regress_fraction
                ),
                "boost_k_multiplier": float(
                    policy.boost_k_multiplier
                ),
                "boost_maps": int(policy.boost_maps),
            }
            for name, policy in elo_policy_grid
        ],
        "map_scope_grid": _map_scope_grid_list(map_scope_grid),
        "roster_churn_grid": _roster_churn_grid_list(
            roster_churn_grid
        ),
        "churn_elo_grid": _churn_elo_grid_list(churn_elo_grid),
        "player_continuity_grid": _player_continuity_grid_list(
            player_continuity_grid
        ),
        "primary": {
            "kind": PRIMARY_KIND,
            "metric": PRIMARY_METRIC,
            "aggregation": "mean over V",
        },
        "secondary": {
            "kinds": list(KINDS),
            "metrics": list(METRICS),
            "subsets": list(subset_descriptions),
        },
        "bootstrap": {
            "draws": int(bootstrap_draws),
            "seed": int(seed),
            "method": (
                "paired match-cluster bootstrap (make_cluster_draws + "
                "paired_bootstrap_delta), common random numbers"
            ),
            "subset_seed_offsets": {
                str(name): int(offset)
                for name, offset in subset_seed_offsets.items()
            },
        },
        "se_formula": (
            "(ci95_high - ci95_low) / (2 * 1.959964)"
        ),
        "selection_rule": (
            "chosen = raw_argmin iff raw_argmin != BASE and "
            "-delta_point > SE; otherwise BASE ('not supported by CV')"
        ),
        "tie_tolerance": TIE_TOLERANCE,
        "tie_break": (
            "BASE, then regress, then boost; smaller magnitude within "
            "a kind; for half-life the longer value wins"
        ),
        "tie_break_map_scope": (
            "BASE, then stint before era, then larger discount"
        ),
        "tie_break_roster_churn": (
            "BASE, then longer half-life"
        ),
        "tie_break_churn_elo": (
            "BASE, then smaller rho"
        ),
        "tie_break_player_continuity": (
            "BASE, then pc_young, then pc_all"
        ),
        "subsets": dict(subset_descriptions),
    }
    if l2_lambda_grid is not None:
        protocol["l2_lambda_grid"] = [
            {
                "config": str(name),
                "l2_lambda": float(value),
            }
            for name, value in l2_lambda_grid
        ]
    return protocol


def load_prior_choices(report: Mapping[str, object]) -> dict:
    """Extract the chosen half-life and Elo choices from a prior report.

    Args:
        report: A parsed prior tuning report (for example task 149's
            decisive JSON). Must carry ``families.half_life``,
            ``families.elo_season`` and the matching ``configs``
            entries.

    Returns:
        A dict with nested ``half_life`` and ``elo_season`` entries.
        Each has ``config`` (chosen config name), ``label`` (chosen
        label) and ``supported_by_cv`` (bool). ``half_life`` also has
        ``half_life_days`` (``None`` for BASE/``inf``, else float) and
        ``elo_season`` has ``season_policy`` (``None`` or a rebuilt
        :class:`features.elo.SeasonPolicy`).

    Raises:
        ValueError: If a required family, chosen block, config or
            params field is missing or malformed.
    """
    try:
        families = report["families"]
        configs = report["configs"]
        half_life_chosen = families["half_life"]["chosen"]
        elo_chosen = families["elo_season"]["chosen"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"prior report is missing family choices: {exc}"
        ) from exc
    for family_name, chosen in (
        ("half_life", half_life_chosen),
        ("elo_season", elo_chosen),
    ):
        for key in ("config", "label", "supported_by_cv"):
            if key not in chosen:
                raise ValueError(
                    f"prior {family_name} chosen block is missing "
                    f"{key!r}"
                )
    half_life_config = str(half_life_chosen["config"])
    elo_config = str(elo_chosen["config"])
    try:
        half_life_params = configs[half_life_config]["params"]
        elo_params = configs[elo_config]["params"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"prior report is missing chosen config params: {exc}"
        ) from exc
    raw_half_life = half_life_params.get("half_life_days")
    if raw_half_life is None:
        half_life_days = None
    else:
        try:
            half_life_days = float(raw_half_life)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "prior half-life_days is not numeric: "
                f"{raw_half_life!r}"
            ) from exc
        if not math.isfinite(half_life_days):
            half_life_days = None
    raw_policy = elo_params.get("season_policy")
    if raw_policy is None:
        season_policy = None
    else:
        try:
            season_policy = SeasonPolicy(
                regress_fraction=raw_policy["regress_fraction"],
                boost_k_multiplier=raw_policy[
                    "boost_k_multiplier"
                ],
                boost_maps=raw_policy["boost_maps"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"prior Elo season_policy is malformed: {exc}"
            ) from exc
    return {
        "half_life": {
            "config": half_life_config,
            "label": half_life_chosen["label"],
            "supported_by_cv": bool(
                half_life_chosen["supported_by_cv"]
            ),
            "half_life_days": half_life_days,
        },
        "elo_season": {
            "config": elo_config,
            "label": elo_chosen["label"],
            "supported_by_cv": bool(
                elo_chosen["supported_by_cv"]
            ),
            "season_policy": season_policy,
        },
    }


def validate_prior_report(
    report: Mapping[str, object],
    *,
    eval_start: str,
    tune_end: str,
    refit_days: int,
    runtime_guard_enabled: bool,
    windows: Sequence[region_splits.EvalWindow],
    eval_row_count: int,
    eval_match_count: int,
    inputs_sha256: Mapping[str, str] | None,
) -> None:
    """Validate a prior report against the current protocol inputs.

    Checks protocol ``eval_start``/``tune_end``/guard switch, window
    ``refit_days`` and starts/ends, validation-set row/match counts,
    input hashes (when both sides are non-``None``) and the presence of
    both prior families. ``git_head`` is deliberately ignored because
    the repository rebase after task 149 changed it without changing
    values.

    Args:
        report: The parsed prior report to validate.
        eval_start: Current first-window start string.
        tune_end: Current exclusive tuning cutoff string.
        refit_days: Current window length in days.
        runtime_guard_enabled: Current runtime-guard switch.
        windows: Current evaluation windows.
        eval_row_count: Current validation-set row count.
        eval_match_count: Current validation-set match count.
        inputs_sha256: Current input file hash mapping, or ``None``.

    Returns:
        Nothing.

    Raises:
        ValueError: If any required prior field is missing or differs
            from the current protocol/windows/V/inputs, or either prior
            family is absent.
    """
    try:
        protocol = report["protocol"]
        prior_windows = report["windows"]
        validation = report["validation_set"]
        families = report["families"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"prior report is missing a required section: {exc}"
        ) from exc
    checks = (
        ("eval_start", protocol.get("eval_start"), eval_start),
        ("tune_end", protocol.get("tune_end"), tune_end),
        (
            "runtime_guard_enabled",
            protocol.get("runtime_guard_enabled"),
            bool(runtime_guard_enabled),
        ),
        ("refit_days", prior_windows.get("refit_days"), int(refit_days)),
    )
    for name, got, expected in checks:
        if got != expected:
            raise ValueError(
                f"prior report {name} {got!r} differs from current "
                f"{expected!r}"
            )
    expected_starts = [
        window.start.strftime("%Y-%m-%d") for window in windows
    ]
    expected_ends = [
        window.end.strftime("%Y-%m-%d") for window in windows
    ]
    if prior_windows.get("starts") != expected_starts:
        raise ValueError(
            "prior report window starts differ from current windows"
        )
    if prior_windows.get("ends") != expected_ends:
        raise ValueError(
            "prior report window ends differ from current windows"
        )
    if validation.get("n_rows") != int(eval_row_count):
        raise ValueError(
            "prior report validation_set.n_rows differs from current "
            f"{validation.get('n_rows')!r} vs {int(eval_row_count)!r}"
        )
    if validation.get("n_matches") != int(eval_match_count):
        raise ValueError(
            "prior report validation_set.n_matches differs from "
            f"current {validation.get('n_matches')!r} vs "
            f"{int(eval_match_count)!r}"
        )
    if inputs_sha256 is not None and report.get("inputs") is not None:
        current_inputs = {
            str(key): str(value)
            for key, value in inputs_sha256.items()
        }
        if dict(report["inputs"]) != current_inputs:
            raise ValueError(
                "prior report inputs differ from current input hashes"
            )
    if not isinstance(families, Mapping) or (
        "half_life" not in families
        or "elo_season" not in families
    ):
        raise ValueError(
            "prior report must contain both half_life and elo_season "
            "families"
        )


def validate_map_scope_report(
    report: Mapping[str, object],
    *,
    eval_start: str,
    tune_end: str,
    refit_days: int,
    runtime_guard_enabled: bool,
    windows: Sequence[region_splits.EvalWindow],
    eval_row_count: int,
    eval_match_count: int,
    inputs_sha256: Mapping[str, str] | None,
) -> None:
    """Validate task 150's map-scope report against this protocol.

    Runs the same protocol/window/validation/inputs checks as
    :func:`validate_prior_report` but requires the ``map_scope`` family
    instead of ``half_life``/``elo_season``. ``git_head`` is ignored.

    Args:
        report: The parsed task-150 map-scope report.
        eval_start: Current first-window start string.
        tune_end: Current exclusive tuning cutoff string.
        refit_days: Current window length in days.
        runtime_guard_enabled: Current runtime-guard switch.
        windows: Current evaluation windows.
        eval_row_count: Current validation-set row count.
        eval_match_count: Current validation-set match count.
        inputs_sha256: Current input file hash mapping, or ``None``.

    Returns:
        Nothing.

    Raises:
        ValueError: If a required section/field is missing, any
            protocol/window/V/input value differs, or the
            ``families.map_scope`` block is absent.
    """
    try:
        protocol = report["protocol"]
        prior_windows = report["windows"]
        validation = report["validation_set"]
        families = report["families"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"map-scope report is missing a required section: {exc}"
        ) from exc
    checks = (
        ("eval_start", protocol.get("eval_start"), eval_start),
        ("tune_end", protocol.get("tune_end"), tune_end),
        (
            "runtime_guard_enabled",
            protocol.get("runtime_guard_enabled"),
            bool(runtime_guard_enabled),
        ),
        ("refit_days", prior_windows.get("refit_days"), int(refit_days)),
    )
    for name, got, expected in checks:
        if got != expected:
            raise ValueError(
                f"map-scope report {name} {got!r} differs from current "
                f"{expected!r}"
            )
    expected_starts = [
        window.start.strftime("%Y-%m-%d") for window in windows
    ]
    expected_ends = [
        window.end.strftime("%Y-%m-%d") for window in windows
    ]
    if prior_windows.get("starts") != expected_starts:
        raise ValueError(
            "map-scope report window starts differ from current windows"
        )
    if prior_windows.get("ends") != expected_ends:
        raise ValueError(
            "map-scope report window ends differ from current windows"
        )
    if validation.get("n_rows") != int(eval_row_count):
        raise ValueError(
            "map-scope report validation_set.n_rows differs from "
            f"current {validation.get('n_rows')!r} vs "
            f"{int(eval_row_count)!r}"
        )
    if validation.get("n_matches") != int(eval_match_count):
        raise ValueError(
            "map-scope report validation_set.n_matches differs from "
            f"current {validation.get('n_matches')!r} vs "
            f"{int(eval_match_count)!r}"
        )
    if inputs_sha256 is not None and report.get("inputs") is not None:
        current_inputs = {
            str(key): str(value)
            for key, value in inputs_sha256.items()
        }
        if dict(report["inputs"]) != current_inputs:
            raise ValueError(
                "map-scope report inputs differ from current hashes"
            )
    if not isinstance(families, Mapping) or (
        "map_scope" not in families
    ):
        raise ValueError(
            "map-scope report must contain the map_scope family"
        )


def validate_roster_churn_report(
    report: Mapping[str, object],
    *,
    eval_start: str,
    tune_end: str,
    refit_days: int,
    runtime_guard_enabled: bool,
    windows: Sequence[region_splits.EvalWindow],
    eval_row_count: int,
    eval_match_count: int,
    inputs_sha256: Mapping[str, str] | None,
) -> None:
    """Validate task 152's roster-churn report against this protocol.

    Runs the same protocol/window/validation/inputs checks as
    :func:`validate_map_scope_report` but requires the
    ``roster_churn`` family instead of ``map_scope``. ``git_head`` is
    ignored (152's report records a rewritten-history head).

    Args:
        report: The parsed task-152 roster-churn report.
        eval_start: Current first-window start string.
        tune_end: Current exclusive tuning cutoff string.
        refit_days: Current window length in days.
        runtime_guard_enabled: Current runtime-guard switch.
        windows: Current evaluation windows.
        eval_row_count: Current validation-set row count.
        eval_match_count: Current validation-set match count.
        inputs_sha256: Current input file hash mapping, or ``None``.

    Returns:
        Nothing.

    Raises:
        ValueError: If a required section/field is missing, any
            protocol/window/V/input value differs, or the
            ``families.roster_churn`` block is absent.
    """
    try:
        protocol = report["protocol"]
        prior_windows = report["windows"]
        validation = report["validation_set"]
        families = report["families"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "roster-churn report is missing a required section: "
            f"{exc}"
        ) from exc
    checks = (
        ("eval_start", protocol.get("eval_start"), eval_start),
        ("tune_end", protocol.get("tune_end"), tune_end),
        (
            "runtime_guard_enabled",
            protocol.get("runtime_guard_enabled"),
            bool(runtime_guard_enabled),
        ),
        (
            "refit_days",
            prior_windows.get("refit_days"),
            int(refit_days),
        ),
    )
    for name, got, expected in checks:
        if got != expected:
            raise ValueError(
                f"roster-churn report {name} {got!r} differs from "
                f"current {expected!r}"
            )
    expected_starts = [
        window.start.strftime("%Y-%m-%d") for window in windows
    ]
    expected_ends = [
        window.end.strftime("%Y-%m-%d") for window in windows
    ]
    if prior_windows.get("starts") != expected_starts:
        raise ValueError(
            "roster-churn report window starts differ from current "
            "windows"
        )
    if prior_windows.get("ends") != expected_ends:
        raise ValueError(
            "roster-churn report window ends differ from current "
            "windows"
        )
    if validation.get("n_rows") != int(eval_row_count):
        raise ValueError(
            "roster-churn report validation_set.n_rows differs from "
            f"current {validation.get('n_rows')!r} vs "
            f"{int(eval_row_count)!r}"
        )
    if validation.get("n_matches") != int(eval_match_count):
        raise ValueError(
            "roster-churn report validation_set.n_matches differs "
            f"from current {validation.get('n_matches')!r} vs "
            f"{int(eval_match_count)!r}"
        )
    if inputs_sha256 is not None and report.get("inputs") is not None:
        current_inputs = {
            str(key): str(value)
            for key, value in inputs_sha256.items()
        }
        if dict(report["inputs"]) != current_inputs:
            raise ValueError(
                "roster-churn report inputs differ from current hashes"
            )
    if not isinstance(families, Mapping) or (
        "roster_churn" not in families
    ):
        raise ValueError(
            "roster-churn report must contain the roster_churn family"
        )


def _churn_value_label(value: float) -> str:
    """Return the canonical label for one churn value.

    Args:
        value: The churn float.

    Returns:
        ``"0"``, ``"1/3"``, ``"4/7"`` or the float repr.

    Raises:
        Nothing.
    """
    if value == 0.0:
        return "0"
    if abs(value - 1.0 / 3.0) < 1e-12:
        return "1/3"
    if abs(value - 4.0 / 7.0) < 1e-12:
        return "4/7"
    return repr(float(value))


def _churn_elo_event_summary(
    matches_df: pd.DataFrame, events
) -> dict:
    """Summarise opener churn events per season.

    Args:
        matches_df: The truncated matches table (needs
            ``match_id`` and ``season``).
        events: Event tuples from
            :func:`features.roster_churn.
            season_opener_churn_events`.

    Returns:
        A dict with ``n_events_by_season``,
        ``n_nonzero_by_season`` and
        ``churn_value_counts_by_season`` (season keys as strings).

    Raises:
        KeyError: If ``matches_df`` lacks ``match_id`` or ``season``.
    """
    season_by_match = {
        str(row.match_id): int(row.season)
        for row in matches_df.itertuples(index=False)
    }
    seasons = sorted(
        {int(value) for value in matches_df["season"].dropna()}
    )
    n_events = {str(season): 0 for season in seasons}
    n_nonzero = {str(season): 0 for season in seasons}
    value_counts = {str(season): {} for season in seasons}
    for _team, mid, _date_ns, churn in events:
        season = str(season_by_match[str(mid)])
        n_events[season] = n_events.get(season, 0) + 1
        if churn != 0.0:
            n_nonzero[season] = n_nonzero.get(season, 0) + 1
        bucket = value_counts.setdefault(season, {})
        label = _churn_value_label(churn)
        bucket[label] = bucket.get(label, 0) + 1
    value_counts = {
        season: dict(sorted(bucket.items()))
        for season, bucket in value_counts.items()
    }
    return {
        "n_events_by_season": n_events,
        "n_nonzero_by_season": n_nonzero,
        "churn_value_counts_by_season": value_counts,
    }


def load_map_scope_choice(
    report: Mapping[str, object],
) -> tuple[str, MapScopePolicy | None, bool]:
    """Rebuild task 150's chosen map-scope config from its report.

    Args:
        report: The parsed task-150 map-scope report. Needs
            ``families.map_scope.chosen`` and the matching
            ``configs[chosen]["params"]["map_scope_policy"]``.

    Returns:
        A ``(config_name, policy, supported_by_cv)`` tuple where
        ``policy`` is ``None`` for BASE or a rebuilt
        :class:`features.map_win_rate.MapScopePolicy`.

    Raises:
        ValueError: If the chosen block or chosen config params are
            missing/malformed, or the policy fields are invalid.
    """
    try:
        families = report["families"]
        configs = report["configs"]
        chosen = families["map_scope"]["chosen"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"map-scope report is missing family choice: {exc}"
        ) from exc
    for key in ("config", "label", "supported_by_cv"):
        if key not in chosen:
            raise ValueError(
                f"map-scope chosen block is missing {key!r}"
            )
    config_name = str(chosen["config"])
    try:
        params = configs[config_name]["params"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"map-scope report is missing chosen config params: {exc}"
        ) from exc
    raw_policy = params.get("map_scope_policy")
    if raw_policy is None:
        policy = None
    else:
        try:
            policy = MapScopePolicy(
                scope=raw_policy["scope"],
                discount=raw_policy["discount"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"map-scope chosen policy is malformed: {exc}"
            ) from exc
    return (
        config_name,
        policy,
        bool(chosen["supported_by_cv"]),
    )


def combined_three_family_plan(
    prior_choices: Mapping[str, object],
    map_scope_choice: Mapping[str, object],
) -> dict:
    """Apply the pre-registered three-family combined-config rule.

    Args:
        prior_choices: The dict returned by :func:`load_prior_choices`
            for the prior (task 149) report.
        map_scope_choice: A dict for the current map-scope family with
            ``config``, ``label``, ``supported_by_cv`` and
            ``map_scope_policy`` (``None`` for BASE).

    Returns:
        A dict with ``status`` (``"none"``, ``"reference"`` or
        ``"run"``), ``non_base_families`` (ordered family names),
        ``reference_config`` (config name or ``None``),
        ``reference_family`` (family name or ``None``) and
        ``config_spec`` (a ``combined3`` :class:`ConfigSpec` for
        ``"run"``, else ``None``).

    Raises:
        ValueError: If the choices are missing fields or carry invalid
            policy objects.
    """
    if not isinstance(prior_choices, Mapping) or not isinstance(
        map_scope_choice, Mapping
    ):
        raise ValueError(  # noqa: TRY004 — ValueError contract
            "prior_choices and map_scope_choice must be mappings"
        )
    try:
        half_life = prior_choices["half_life"]
        elo_season = prior_choices["elo_season"]
    except KeyError as exc:
        raise ValueError(
            f"prior choices are missing {exc}"
        ) from exc
    half_life_days = half_life.get("half_life_days")
    season_policy = elo_season.get("season_policy")
    map_policy = map_scope_choice.get("map_scope_policy")
    if season_policy is not None and not isinstance(
        season_policy, SeasonPolicy
    ):
        raise ValueError(
            "prior Elo choice must be a SeasonPolicy or None"
        )
    if map_policy is not None and not isinstance(
        map_policy, MapScopePolicy
    ):
        raise ValueError(
            "map_scope choice must be a MapScopePolicy or None"
        )
    non_base: list[str] = []
    if half_life_days is not None:
        non_base.append("half_life")
    if season_policy is not None:
        non_base.append("elo_season")
    if map_policy is not None:
        non_base.append("map_scope")
    if not non_base:
        return {
            "status": "none",
            "non_base_families": [],
            "reference_config": None,
            "reference_family": None,
            "config_spec": None,
        }
    if len(non_base) == 1:
        family = non_base[0]
        if family == "half_life":
            reference_config = str(half_life["config"])
        elif family == "elo_season":
            reference_config = str(elo_season["config"])
        else:
            reference_config = str(map_scope_choice["config"])
        return {
            "status": "reference",
            "non_base_families": non_base,
            "reference_config": reference_config,
            "reference_family": family,
            "config_spec": None,
        }
    combined_spec = ConfigSpec(
        name="combined3",
        family="combined3",
        label="combined3",
        half_life_days=(
            None
            if half_life_days is None
            else float(half_life_days)
        ),
        season_policy=season_policy,
        map_scope_policy=map_policy,
    )
    return {
        "status": "run",
        "non_base_families": non_base,
        "reference_config": "combined3",
        "reference_family": "combined3",
        "config_spec": combined_spec,
    }


def run_tune(
    tables: Sequence[pd.DataFrame],
    *,
    form_name: str = EXPECTED_FORM,
    half_life_grid: Sequence[float] = HALF_LIFE_GRID,
    elo_policy_grid: Sequence[tuple[str, SeasonPolicy]] = (
        ELO_POLICY_GRID
    ),
    families: Sequence[str] = FAMILIES,
    map_scope_grid: Sequence[tuple[str, MapScopePolicy]] = (
        MAP_SCOPE_GRID
    ),
    prior_report: Mapping[str, object] | None = None,
    roster_churn_grid: Sequence[tuple[str, float]] = (
        ROSTER_CHURN_GRID
    ),
    churn_elo_grid: Sequence[tuple[str, float]] = (
        CHURN_ELO_GRID
    ),
    player_continuity_grid: Sequence[tuple[str, str]] = (
        PLAYER_CONTINUITY_GRID
    ),
    l2_lambda_grid: Sequence[tuple[str, float]] = L2_LAMBDA_GRID,
    roster_overrides: Sequence[tuple] = (),
    identity_overrides_sha256: str | None = None,
    identity_overrides_path: str | None = None,
    map_scope_report: Mapping[str, object] | None = None,
    roster_churn_report: Mapping[str, object] | None = None,
    tune_end: str = TUNE_END,
    eval_start: str = EVAL_START,
    refit_days: int = DEFAULT_REFIT_DAYS,
    guarded_refit_days: int = GUARDED_REFIT_DAYS,
    runtime_guard_seconds: float = RUNTIME_GUARD_SECONDS,
    runtime_guard_enabled: bool = True,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_SEED,
    inputs_sha256: Mapping[str, str] | None = None,
    checkpoint_dir: Path | str,
    git_head: str = "unknown",
) -> dict:
    """Run the pre-registered temporal-policy CV and return the report.

    Args:
        tables: The ``(matches, maps, labels, player_map_stats,
            veto_actions)`` 5-tuple.
        form_name: The model form name (must be ``m48_sep_wide``).
        half_life_grid: Candidate half-lives (must include ``inf``).
        elo_policy_grid: Candidate ``(name, SeasonPolicy)`` pairs.
        families: Families to tune (subset of
            :data:`KNOWN_FAMILIES`).
        map_scope_grid: Candidate ``(name, MapScopePolicy)`` pairs for
            the ``map_scope`` family.
        prior_report: Optional dict with ``path``, ``sha256`` and the
            parsed ``report`` of the prior (task 149) run, used to
            validate protocol agreement and compute the three-family
            combined config.
        roster_churn_grid: Candidate ``(name, half_life_days)`` pairs
            for the ``roster_churn`` family.
        churn_elo_grid: Candidate ``(name, rho)`` pairs for the
            ``churn_elo`` family.
        player_continuity_grid: Candidate ``(name, scope)`` pairs
            for the ``player_continuity`` family.
        l2_lambda_grid: Candidate ``(name, lambda)`` pairs for the
            ``l2_lambda`` family (default :data:`L2_LAMBDA_GRID`).
        roster_overrides: Roster overrides attached to every
            roster-churn candidate policy.
        identity_overrides_sha256: The identity-overrides file sha256
            recorded in the fingerprint, or ``None``.
        identity_overrides_path: The identity-overrides file path for
            the report, or ``None``.
        map_scope_report: Optional dict with ``path``, ``sha256`` and
            the parsed ``report`` of task 150; validated before any
            config is evaluated and used for the roster-churn era_d00
            follow-up. Required when ``roster_churn`` runs.
        roster_churn_report: Optional dict with ``path``, ``sha256``
            and the parsed ``report`` of task 152; validated before
            any config is evaluated and required with
            ``map_scope_report`` when ``churn_elo`` runs.
        tune_end: Exclusive cutoff date string.
        eval_start: First evaluation window start string.
        refit_days: Initial window length in days.
        guarded_refit_days: Window length used if the runtime guard
            fires.
        runtime_guard_seconds: Baseline wall-time threshold in seconds.
        runtime_guard_enabled: Whether the runtime guard may switch
            ``refit_days`` to ``guarded_refit_days``; ``False`` pins
            ``refit_days`` for every config and records the guard as
            disabled (the M43.5 amendment).
        bootstrap_draws: Number of paired bootstrap draws.
        seed: Bootstrap base RNG seed.
        inputs_sha256: Optional mapping of input file path to its
            sha256 hex digest; recorded in the report under ``inputs``
            and in the checkpoint fingerprint so a data or config
            change forces a recompute.
        checkpoint_dir: Directory for per-config JSON checkpoints.
        git_head: Git HEAD string recorded in the fingerprint/report.

    Returns:
        The report dict (JSON-serialisable, not yet written).

    Raises:
        ValueError: If ``form_name`` is not ``m48_sep_wide``, a grid
            lacks BASE or a map-scope/roster-churn entry is invalid,
            ``bootstrap_draws`` is not positive, a scored season has no
            early-season cutoff, the prior or map-scope report
            mismatches the current protocol/windows/V/inputs, a
            roster-churn run lacks ``map_scope_report``, a churn-Elo
            run lacks ``map_scope_report`` or ``roster_churn_report``,
            a churn-Elo run's task-152 report chose a non-BASE config,
            a player-continuity run lacks ``map_scope_report``,
            truncation or a fit fails, or the V row sets disagree.
        KeyError: If a table/column is missing (propagated).
    """
    total_start = time.perf_counter()
    if form_name != EXPECTED_FORM:
        raise ValueError(
            f"adopted model form is {form_name!r}; expected "
            f"{EXPECTED_FORM!r}"
        )
    if int(bootstrap_draws) < 1:
        raise ValueError(
            "bootstrap_draws must be >= 1, got "
            f"{bootstrap_draws}"
        )
    normalized_inputs = (
        None
        if inputs_sha256 is None
        else {
            str(key): str(value)
            for key, value in sorted(inputs_sha256.items())
        }
    )
    form = _shared.MODEL_FORM_SPECS[form_name]
    record_detail = "l2_lambda" in families
    specs, family_entries = build_config_specs(
        half_life_grid,
        elo_policy_grid,
        families,
        map_scope_grid=map_scope_grid,
        roster_churn_grid=roster_churn_grid,
        churn_elo_grid=churn_elo_grid,
        player_continuity_grid=player_continuity_grid,
        roster_overrides=roster_overrides,
        l2_lambda_grid=l2_lambda_grid,
    )
    checkpoint_path = Path(checkpoint_dir)
    truncated, truncation_counts = truncate_tables(
        tables, tune_end
    )
    matches_df, maps_df, labels_df, pms_df, veto_df = truncated
    excluded_maps: list[dict] = []

    def _prepare_played_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
        """Build played feature rows and match dates from current tables.

        Args:
            Nothing (reads the enclosing current tables).

        Returns:
            A ``(played_rows, match_dates)`` tuple.

        Raises:
            ValueError / KeyError: Propagated from
                ``build_feature_rows``.
        """
        feature_rows, _series, _exclusions = build_feature_rows(
            matches_df, maps_df, labels_df, veto_df
        )
        played_mask = feature_rows["is_played"].to_numpy(dtype=bool)
        played = feature_rows.loc[played_mask].reset_index(
            drop=True
        )
        dates = matches_df[
            [asof.MATCH_ID_COL, asof.DATE_COL]
        ].reset_index(drop=True)
        return played, dates

    played_rows, match_dates = _prepare_played_rows()
    X_base: np.ndarray | None = None
    base_feature_seconds = 0.0

    def _build_base_matrix() -> tuple[np.ndarray, float]:
        """Build the unweighted base design matrix and time it.

        Args:
            Nothing (reads the enclosing form, tables and rows).

        Returns:
            A ``(matrix, feature_seconds)`` tuple.

        Raises:
            ValueError / KeyError: Propagated from the feature
                builder.
        """
        config = make_model_form_config(
            form_name,
            form,
            matches_df,
            maps_df,
            pms_df,
            season_policy=None,
            half_life_days=None,
        )
        feature_start = time.perf_counter()
        matrix = config.feature_fn(played_rows)
        return matrix, time.perf_counter() - feature_start

    try:
        X_base, base_feature_seconds = _build_base_matrix()
    except ValueError:
        maps_kept, labels_kept, pms_kept, dropped = (
            _apply_first_blood_exclusion(
                maps_df, labels_df, pms_df
            )
        )
        if not dropped:
            raise
        maps_df, labels_df, pms_df = (
            maps_kept,
            labels_kept,
            pms_kept,
        )
        excluded_maps = dropped
        played_rows, match_dates = _prepare_played_rows()
        X_base, base_feature_seconds = _build_base_matrix()

    def _setup_windows(
        chosen_refit_days: int,
    ) -> tuple[list, pd.DataFrame, dict]:
        """Build windows, V and the protocol fingerprint.

        Args:
            chosen_refit_days: Window length in days.

        Returns:
            A ``(windows, eval_rows, fingerprint)`` tuple.

        Raises:
            ValueError: If window construction or date parsing fails
                (propagated).
        """
        windows = region_splits.build_windows(
            match_dates,
            eval_start,
            int(chosen_refit_days),
            eval_end=tune_end,
        )
        parsed_played = asof.parse_date_column(
            played_rows[asof.DATE_COL]
        )
        in_window = _window_mask(parsed_played, windows)
        eval_rows = played_rows[in_window].reset_index(
            drop=True
        )
        fingerprint = _protocol_fingerprint(
            windows,
            int(chosen_refit_days),
            git_head,
            form_name,
            half_life_grid,
            elo_policy_grid,
            tune_end,
            runtime_guard_enabled=bool(runtime_guard_enabled),
            inputs_sha256=normalized_inputs,
            map_scope_grid=map_scope_grid,
            roster_churn_grid=roster_churn_grid,
            identity_overrides_sha256=identity_overrides_sha256,
            churn_elo_grid=churn_elo_grid,
            roster_churn_report_sha256=(
                None
                if roster_churn_report is None
                else roster_churn_report.get("sha256")
            ),
            player_continuity_grid=player_continuity_grid,
            record_detail=record_detail,
        )
        return windows, eval_rows, fingerprint

    shared_kwargs = {
        "form_name": form_name,
        "form": form,
        "matches_df": matches_df,
        "maps_df": maps_df,
        "pms_df": pms_df,
        "played_rows": played_rows,
        "match_dates": match_dates,
        "record_detail": record_detail,
    }
    base_spec = specs["base"]
    base_path = _checkpoint_path(checkpoint_path, "base")
    existing_base = _load_checkpoint(base_path)

    windows, eval_rows, fingerprint = _setup_windows(refit_days)
    map_scope_choice_data = None
    if map_scope_report is not None:
        if not isinstance(map_scope_report, Mapping):
            raise ValueError("map_scope_report must be a mapping")
        map_parsed = map_scope_report.get("report")
        if map_parsed is None:
            raise ValueError(
                "map_scope_report must carry a parsed 'report'"
            )
        validate_map_scope_report(
            map_parsed,
            eval_start=eval_start,
            tune_end=tune_end,
            refit_days=int(fingerprint["refit_days"]),
            runtime_guard_enabled=bool(runtime_guard_enabled),
            windows=windows,
            eval_row_count=len(eval_rows),
            eval_match_count=int(
                eval_rows[asof.MATCH_ID_COL].nunique()
            ),
            inputs_sha256=normalized_inputs,
        )
        map_config, map_policy, _map_supported = (
            load_map_scope_choice(map_parsed)
        )
        map_scope_choice_data = {
            "path": map_scope_report.get("path"),
            "sha256": map_scope_report.get("sha256"),
            "chosen_config": map_config,
            "chosen_policy": map_policy,
        }
    if "roster_churn" in families and map_scope_report is None:
        raise ValueError(
            "roster_churn requires map_scope_report"
        )
    if "churn_elo" in families and map_scope_report is None:
        raise ValueError(
            "churn_elo requires map_scope_report"
        )
    if "churn_elo" in families and roster_churn_report is None:
        raise ValueError(
            "churn_elo requires roster_churn_report"
        )
    if "player_continuity" in families and map_scope_report is None:
        raise ValueError(
            "player_continuity requires map_scope_report"
        )
    roster_churn_data = None
    if roster_churn_report is not None:
        if not isinstance(roster_churn_report, Mapping):
            raise ValueError(
                "roster_churn_report must be a mapping"
            )
        roster_parsed = roster_churn_report.get("report")
        if roster_parsed is None:
            raise ValueError(
                "roster_churn_report must carry a parsed 'report'"
            )
        validate_roster_churn_report(
            roster_parsed,
            eval_start=eval_start,
            tune_end=tune_end,
            refit_days=int(fingerprint["refit_days"]),
            runtime_guard_enabled=bool(runtime_guard_enabled),
            windows=windows,
            eval_row_count=len(eval_rows),
            eval_match_count=int(
                eval_rows[asof.MATCH_ID_COL].nunique()
            ),
            inputs_sha256=normalized_inputs,
        )
        try:
            chosen_config = str(
                roster_parsed["families"]["roster_churn"][
                    "chosen"
                ]["config"]
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "roster-churn report is missing the chosen config: "
                f"{exc}"
            ) from exc
        if "churn_elo" in families and chosen_config != "base":
            raise ValueError(
                "pre-registered \u00d7 152-chosen follow-up not "
                "implemented; stop"
            )
        roster_churn_data = {
            "path": roster_churn_report.get("path"),
            "sha256": roster_churn_report.get("sha256"),
            "chosen_config": chosen_config,
        }
    if prior_report is not None:
        if not isinstance(prior_report, Mapping):
            raise ValueError("prior_report must be a mapping")
        prior_parsed = prior_report.get("report")
        if prior_parsed is None:
            raise ValueError(
                "prior_report must carry a parsed 'report'"
            )
        validate_prior_report(
            prior_parsed,
            eval_start=eval_start,
            tune_end=tune_end,
            refit_days=int(fingerprint["refit_days"]),
            runtime_guard_enabled=bool(runtime_guard_enabled),
            windows=windows,
            eval_row_count=len(eval_rows),
            eval_match_count=int(
                eval_rows[asof.MATCH_ID_COL].nunique()
            ),
            inputs_sha256=normalized_inputs,
        )
    guard = None
    if (
        runtime_guard_enabled
        and guarded_refit_days != refit_days
        and existing_base is not None
        and existing_base.get("runtime_guard", {}).get("triggered")
    ):
        guarded_windows, guarded_eval, guarded_fp = _setup_windows(
            guarded_refit_days
        )
        if existing_base.get("fingerprint") == guarded_fp:
            logger.info(
                "resume: baseline checkpoint records a triggered "
                "runtime guard; using refit_days=%s",
                guarded_refit_days,
            )
            windows = guarded_windows
            eval_rows = guarded_eval
            fingerprint = guarded_fp
            guard = dict(existing_base["runtime_guard"])
    final_refit_days = int(fingerprint["refit_days"])
    base_checkpoint, maybe_base_x = _ensure_checkpoint(
        base_spec,
        checkpoint_dir=checkpoint_path,
        fingerprint=fingerprint,
        windows=windows,
        eval_rows=eval_rows,
        X=X_base,
        feature_seconds=float(base_feature_seconds),
        **shared_kwargs,
    )
    if maybe_base_x is not None:
        X_base = maybe_base_x
    if guard is None:
        base_runtime = float(base_checkpoint["runtime_seconds"])
        if not runtime_guard_enabled:
            guard = _guard_record(
                False,
                int(refit_days),
                int(final_refit_days),
                base_runtime,
                float(runtime_guard_seconds),
                enabled=False,
            )
        else:
            triggered = (
                base_runtime > float(runtime_guard_seconds)
                and int(guarded_refit_days) != int(final_refit_days)
            )
            if triggered:
                logger.info(
                    "runtime guard: baseline %.1fs > %.1fs; switching "
                    "refit_days %s -> %s",
                    base_runtime,
                    float(runtime_guard_seconds),
                    final_refit_days,
                    guarded_refit_days,
                )
                guard = _guard_record(
                    True,
                    int(refit_days),
                    int(guarded_refit_days),
                    base_runtime,
                    float(runtime_guard_seconds),
                )
                windows, eval_rows, fingerprint = _setup_windows(
                    guarded_refit_days
                )
                final_refit_days = int(guarded_refit_days)
                base_checkpoint, maybe_x = _ensure_checkpoint(
                    base_spec,
                    checkpoint_dir=checkpoint_path,
                    fingerprint=fingerprint,
                    windows=windows,
                    eval_rows=eval_rows,
                    X=X_base,
                    feature_seconds=float(
                        base_checkpoint.get("feature_seconds", 0.0)
                    ),
                    **shared_kwargs,
                )
                if maybe_x is not None:
                    X_base = maybe_x
            else:
                guard = _guard_record(
                    False,
                    int(refit_days),
                    int(final_refit_days),
                    base_runtime,
                    float(runtime_guard_seconds),
                )
        base_checkpoint["runtime_guard"] = guard
        _write_checkpoint(base_path, base_checkpoint)

    def _get_x_base() -> np.ndarray:
        """Return the shared unweighted feature matrix, building it once.

        Args:
            Nothing (reads the enclosing played rows and tables).

        Returns:
            The ``(n, 13)`` or region-width design matrix for
            ``played_rows``.

        Raises:
            ValueError/KeyError: Propagated from the feature builder.
        """
        nonlocal X_base
        if X_base is None:
            config = make_model_form_config(
                form_name,
                form,
                matches_df,
                maps_df,
                pms_df,
                season_policy=None,
                half_life_days=None,
            )
            X_base = config.feature_fn(played_rows)
        return X_base

    for name, spec in specs.items():
        if name == "base":
            continue
        X_override = None
        if (
            spec.season_policy is None
            and spec.map_scope_policy is None
            and spec.roster_churn_policy is None
            and spec.churn_elo_policy is None
            and spec.player_continuity_policy is None
        ):
            X_override = _get_x_base()
        _ensure_checkpoint(
            spec,
            checkpoint_dir=checkpoint_path,
            fingerprint=fingerprint,
            windows=windows,
            eval_rows=eval_rows,
            X=X_override,
            **shared_kwargs,
        )

    checkpoints: dict[str, dict] = {}
    for name in specs:
        loaded = _load_checkpoint(
            _checkpoint_path(checkpoint_path, name)
        )
        if loaded is None:
            raise ValueError(
                f"missing checkpoint for config {name!r}"
            )
        checkpoints[name] = loaded
    expected_keys = _v_row_keys(eval_rows)
    _assert_same_v_rows(
        expected_keys,
        _checkpoint_keys(checkpoints["base"]),
        "base",
    )
    for name, checkpoint in checkpoints.items():
        _assert_same_v_rows(
            _checkpoint_keys(checkpoints["base"]),
            _checkpoint_keys(checkpoint),
            name,
        )
    subset_masks = _subset_masks(eval_rows)
    scored_years = _scored_years(eval_rows)
    subset_offsets = _subset_offsets(scored_years)
    subset_descriptions = _subset_descriptions(scored_years)
    parsed_played_dates = asof.parse_date_column(
        played_rows[asof.DATE_COL]
    )
    warmup_mask = parsed_played_dates < asof.parse_query_date(
        eval_start
    )
    warmup_years = sorted(
        {
            int(year)
            for year in parsed_played_dates[warmup_mask]
            .dt.year.tolist()
        }
    )
    draws_by_subset = _draw_matrices(
        eval_rows, subset_masks, bootstrap_draws, seed
    )
    base_checkpoint = checkpoints["base"]
    config_reports: dict[str, dict] = {}
    for name, checkpoint in checkpoints.items():
        config_reports[name] = _config_metrics_report(
            checkpoint,
            base_checkpoint,
            subset_masks,
            draws_by_subset,
            windows,
        )
    family_reports: dict[str, dict] = {}
    for family in families:
        family_reports[family] = _family_report(
            family,
            family_entries[family],
            config_reports,
        )
    combined_report = None
    if (
        "half_life" in family_reports
        and "elo_season" in family_reports
        and family_reports["half_life"]["chosen"][
            "supported_by_cv"
        ]
        and family_reports["elo_season"]["chosen"][
            "supported_by_cv"
        ]
    ):
        chosen_hl_name = family_reports["half_life"]["chosen"][
            "config"
        ]
        chosen_elo_name = family_reports["elo_season"]["chosen"][
            "config"
        ]
        half_life_spec = specs[chosen_hl_name]
        elo_spec = specs[chosen_elo_name]
        combined_spec = ConfigSpec(
            name="combined",
            family="combined",
            label="combined",
            half_life_days=half_life_spec.half_life_days,
            season_policy=elo_spec.season_policy,
        )
        _ensure_checkpoint(
            combined_spec,
            checkpoint_dir=checkpoint_path,
            fingerprint=fingerprint,
            windows=windows,
            eval_rows=eval_rows,
            **shared_kwargs,
        )
        combined_checkpoint = _load_checkpoint(
            _checkpoint_path(checkpoint_path, "combined")
        )
        if combined_checkpoint is None:
            raise ValueError("missing checkpoint for config 'combined'")
        _assert_same_v_rows(
            _checkpoint_keys(checkpoints["base"]),
            _checkpoint_keys(combined_checkpoint),
            "combined",
        )
        checkpoints["combined"] = combined_checkpoint
        config_reports["combined"] = _config_metrics_report(
            combined_checkpoint,
            base_checkpoint,
            subset_masks,
            draws_by_subset,
            windows,
        )
        combined_primary = config_reports["combined"]["primary"]
        combined_report = {
            "config": "combined",
            "params": dict(combined_checkpoint["params"]),
            "half_life_days": combined_checkpoint["params"][
                "half_life_days"
            ],
            "season_policy": combined_checkpoint["params"][
                "season_policy"
            ],
            "primary": {
                "point": combined_primary["point"],
                "delta_vs_base": combined_primary[
                    "delta_vs_base"
                ],
            },
            "note": (
                "reported, never selected; combination of the two "
                "families' chosen non-BASE values"
            ),
        }
    else:
        combined_report = None
    combined_three_report = None
    if "map_scope" in family_reports and prior_report is not None:
        prior_path = str(prior_report.get("path"))
        prior_sha = str(prior_report.get("sha256"))
        prior_parsed = prior_report["report"]
        prior_choices = load_prior_choices(prior_parsed)
        map_chosen = family_reports["map_scope"]["chosen"]
        map_spec = specs[map_chosen["config"]]
        map_scope_choice = {
            "config": map_chosen["config"],
            "label": map_chosen["label"],
            "supported_by_cv": bool(
                map_chosen["supported_by_cv"]
            ),
            "map_scope_policy": map_spec.map_scope_policy,
        }
        plan = combined_three_family_plan(
            prior_choices, map_scope_choice
        )
        status = plan["status"]
        ref_config = plan["reference_config"]
        primary = None
        if status == "run":
            combined_spec = plan["config_spec"]
            combined_fp = dict(fingerprint)
            combined_fp["combined_params"] = _params_dict(
                combined_spec
            )
            combined_fp["prior_report_sha256"] = prior_sha
            _ensure_checkpoint(
                combined_spec,
                checkpoint_dir=checkpoint_path,
                fingerprint=combined_fp,
                windows=windows,
                eval_rows=eval_rows,
                **shared_kwargs,
            )
            combined_checkpoint = _load_checkpoint(
                _checkpoint_path(checkpoint_path, "combined3")
            )
            if combined_checkpoint is None:
                raise ValueError(
                    "missing checkpoint for config 'combined3'"
                )
            _assert_same_v_rows(
                _checkpoint_keys(checkpoints["base"]),
                _checkpoint_keys(combined_checkpoint),
                "combined3",
            )
            checkpoints["combined3"] = combined_checkpoint
            config_reports["combined3"] = _config_metrics_report(
                combined_checkpoint,
                base_checkpoint,
                subset_masks,
                draws_by_subset,
                windows,
            )
            combined_primary = config_reports["combined3"][
                "primary"
            ]
            primary = {
                "point": combined_primary["point"],
                "delta_vs_base": combined_primary[
                    "delta_vs_base"
                ],
            }
        elif status == "reference":
            if ref_config in config_reports:
                ref_primary = config_reports[ref_config][
                    "primary"
                ]
                primary = {
                    "point": ref_primary["point"],
                    "delta_vs_base": ref_primary[
                        "delta_vs_base"
                    ],
                }
            else:
                prior_configs = prior_parsed.get("configs", {})
                if ref_config not in prior_configs:
                    raise ValueError(
                        f"referenced config {ref_config!r} missing "
                        "from prior report configs"
                    )
                prior_primary = prior_configs[ref_config][
                    "primary"
                ]
                primary = {
                    "point": prior_primary["point"],
                    "delta_vs_base": prior_primary[
                        "delta_vs_base"
                    ],
                    "source": "prior_report",
                }
        if status == "none":
            note = (
                "0 non-BASE families (149 half-life BASE, 149 Elo "
                "BASE, 150 map_scope BASE); nothing is combined"
            )
        elif status == "reference":
            source = (
                "prior_report"
                if "prior_report" in (primary or {})
                else "this run"
            )
            note = (
                "exactly 1 non-BASE family; combined config is the "
                f"chosen {plan['reference_family']} candidate "
                f"{ref_config!r}, reported by reference ({source})"
            )
        else:
            note = (
                "at least 2 non-BASE families; combined3 config run "
                "and reported, never selected"
            )
        combined_three_report = {
            "rule": (
                "combined config uses the chosen non-BASE values of "
                "all three families (149 half-life, 149 Elo, 150 map "
                "scope); run only when at least two families are "
                "non-BASE, otherwise reported by reference for exactly "
                "one non-BASE family and null when none is non-BASE"
            ),
            "prior_report": {
                "path": prior_path,
                "sha256": prior_sha,
                "half_life_chosen": prior_choices["half_life"][
                    "label"
                ],
                "elo_chosen": prior_choices["elo_season"][
                    "label"
                ],
            },
            "map_scope_chosen": map_chosen["label"],
            "non_base_families": list(plan["non_base_families"]),
            "status": status,
            "reference_config": ref_config,
            "primary": primary,
            "note": note,
        }
    roster_followups = None
    if "roster_churn" in family_reports:
        chosen_block = family_reports["roster_churn"]["chosen"]
        chosen_name = str(chosen_block["config"])
        map_scope_block = {
            "path": (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["path"]
            ),
            "sha256": (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["sha256"]
            ),
            "chosen_config": (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["chosen_config"]
            ),
            "chosen_policy": (
                None
                if map_scope_choice_data is None
                else _map_scope_policy_dict(
                    map_scope_choice_data["chosen_policy"]
                )
            ),
        }
        if chosen_name == "base":
            roster_followups = {
                "status": "not_run",
                "reason": "roster_churn chose BASE",
                "chosen": chosen_name,
                "map_scope_report": map_scope_block,
                "configs": {},
                "strict_reading": None,
            }
        else:
            chosen_policy = specs[chosen_name].roster_churn_policy
            strict_name = f"{chosen_name}_strict"
            strict_spec = ConfigSpec(
                name=strict_name,
                family="roster_churn_followup",
                label=strict_name,
                half_life_days=None,
                season_policy=None,
                map_scope_policy=None,
                roster_churn_policy=roster_churn.RosterChurnPolicy(
                    chosen_policy.half_life_days,
                    strict_opener=True,
                    roster_overrides=chosen_policy.roster_overrides,
                ),
            )
            combo_name = f"{chosen_name}_x_era_d00"
            era_policy = (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["chosen_policy"]
            )
            followup_specs = [strict_spec]
            if era_policy is not None:
                followup_specs.append(
                    ConfigSpec(
                        name=combo_name,
                        family="roster_churn_followup",
                        label=combo_name,
                        half_life_days=None,
                        season_policy=None,
                        map_scope_policy=era_policy,
                        roster_churn_policy=chosen_policy,
                    )
                )
            followup_configs: dict[str, dict] = {}
            strict_delta = None
            map_scope_sha = (
                None
                if map_scope_report is None
                else map_scope_report.get("sha256")
            )
            for followup_spec in followup_specs:
                followup_fp = dict(fingerprint)
                followup_fp["followup_params"] = _params_dict(
                    followup_spec
                )
                followup_fp["map_scope_report_sha256"] = (
                    map_scope_sha
                )
                _ensure_checkpoint(
                    followup_spec,
                    checkpoint_dir=checkpoint_path,
                    fingerprint=followup_fp,
                    windows=windows,
                    eval_rows=eval_rows,
                    **shared_kwargs,
                )
                followup_ckpt = _load_checkpoint(
                    _checkpoint_path(
                        checkpoint_path, followup_spec.name
                    )
                )
                if followup_ckpt is None:
                    raise ValueError(
                        "missing checkpoint for config "
                        f"{followup_spec.name!r}"
                    )
                _assert_same_v_rows(
                    _checkpoint_keys(checkpoints["base"]),
                    _checkpoint_keys(followup_ckpt),
                    followup_spec.name,
                )
                checkpoints[followup_spec.name] = followup_ckpt
                vs_base = _config_metrics_report(
                    followup_ckpt,
                    base_checkpoint,
                    subset_masks,
                    draws_by_subset,
                    windows,
                )
                vs_chosen = _config_metrics_report(
                    followup_ckpt,
                    checkpoints[chosen_name],
                    subset_masks,
                    draws_by_subset,
                    windows,
                )
                followup_configs[followup_spec.name] = {
                    "params": dict(followup_ckpt["params"]),
                    "primary": vs_base["primary"],
                    "delta_vs_base": vs_base["primary"][
                        "delta_vs_base"
                    ],
                    "delta_vs_chosen": vs_chosen["primary"][
                        "delta_vs_base"
                    ],
                    "metrics": vs_base["metrics"],
                }
                if followup_spec.name == strict_name:
                    strict_delta = vs_base["primary"][
                        "delta_vs_base"
                    ]
            if era_policy is None:
                followup_configs[combo_name] = {
                    "status": "not_run",
                    "reason": "map scope chose BASE",
                }
            chosen_delta = config_reports[chosen_name][
                "primary"
            ]["delta_vs_base"]
            neg_delta_strict = -float(strict_delta["point"])
            neg_delta_chosen = -float(chosen_delta["point"])
            if neg_delta_strict >= 0.5 * neg_delta_chosen:
                strict_reading = (
                    "own-match roster does not drive the gain"
                )
            else:
                strict_reading = (
                    "gain depends on the opener lineup; adoption "
                    "must source the roster ex-ante"
                )
            roster_followups = {
                "status": "run",
                "reason": None,
                "chosen": chosen_name,
                "map_scope_report": map_scope_block,
                "configs": followup_configs,
                "strict_reading": strict_reading,
            }
    churn_elo_followups = None
    if "churn_elo" in family_reports:
        chosen_block = family_reports["churn_elo"]["chosen"]
        chosen_name = str(chosen_block["config"])
        map_scope_block = {
            "path": (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["path"]
            ),
            "sha256": (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["sha256"]
            ),
            "chosen_config": (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["chosen_config"]
            ),
            "chosen_policy": (
                None
                if map_scope_choice_data is None
                else _map_scope_policy_dict(
                    map_scope_choice_data["chosen_policy"]
                )
            ),
        }
        roster_churn_followup_block = {
            "status": "not_applicable",
            "reason": "task 152 roster_churn chose BASE",
            "report_sha256": (
                None
                if roster_churn_report is None
                else roster_churn_report.get("sha256")
            ),
        }
        if chosen_name == "base":
            churn_elo_followups = {
                "status": "not_run",
                "reason": "churn_elo chose BASE",
                "chosen": chosen_name,
                "map_scope_report": map_scope_block,
                "roster_churn_followup": (
                    roster_churn_followup_block
                ),
                "configs": {},
            }
        else:
            chosen_policy = specs[
                chosen_name
            ].churn_elo_policy
            era_policy = (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["chosen_policy"]
            )
            combo_name = f"{chosen_name}_x_era_d00"
            combo_spec = ConfigSpec(
                name=combo_name,
                family="churn_elo_followup",
                label=combo_name,
                half_life_days=None,
                season_policy=None,
                map_scope_policy=era_policy,
                churn_elo_policy=chosen_policy,
            )
            followup_fp = dict(fingerprint)
            followup_fp["followup_params"] = _params_dict(
                combo_spec
            )
            followup_fp["map_scope_report_sha256"] = (
                None
                if map_scope_report is None
                else map_scope_report.get("sha256")
            )
            followup_configs: dict[str, dict] = {}
            if era_policy is None:
                followup_configs[combo_name] = {
                    "status": "not_run",
                    "reason": "map scope chose BASE",
                }
            else:
                _ensure_checkpoint(
                    combo_spec,
                    checkpoint_dir=checkpoint_path,
                    fingerprint=followup_fp,
                    windows=windows,
                    eval_rows=eval_rows,
                    **shared_kwargs,
                )
                combo_ckpt = _load_checkpoint(
                    _checkpoint_path(
                        checkpoint_path, combo_name
                    )
                )
                if combo_ckpt is None:
                    raise ValueError(
                        "missing checkpoint for config "
                        f"{combo_name!r}"
                    )
                _assert_same_v_rows(
                    _checkpoint_keys(checkpoints["base"]),
                    _checkpoint_keys(combo_ckpt),
                    combo_name,
                )
                checkpoints[combo_name] = combo_ckpt
                vs_base = _config_metrics_report(
                    combo_ckpt,
                    base_checkpoint,
                    subset_masks,
                    draws_by_subset,
                    windows,
                )
                vs_chosen = _config_metrics_report(
                    combo_ckpt,
                    checkpoints[chosen_name],
                    subset_masks,
                    draws_by_subset,
                    windows,
                )
                followup_configs[combo_name] = {
                    "params": dict(combo_ckpt["params"]),
                    "primary": vs_base["primary"],
                    "delta_vs_base": vs_base["primary"][
                        "delta_vs_base"
                    ],
                    "delta_vs_chosen": vs_chosen["primary"][
                        "delta_vs_base"
                    ],
                }
            churn_elo_followups = {
                "status": "run",
                "reason": None,
                "chosen": chosen_name,
                "map_scope_report": map_scope_block,
                "roster_churn_followup": (
                    roster_churn_followup_block
                ),
                "configs": followup_configs,
            }
    player_continuity_followups = None
    if "player_continuity" in family_reports:
        chosen_block = family_reports["player_continuity"]["chosen"]
        chosen_name = str(chosen_block["config"])
        map_scope_block = {
            "path": (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["path"]
            ),
            "sha256": (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["sha256"]
            ),
            "chosen_config": (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["chosen_config"]
            ),
            "chosen_policy": (
                None
                if map_scope_choice_data is None
                else _map_scope_policy_dict(
                    map_scope_choice_data["chosen_policy"]
                )
            ),
        }
        if chosen_name == "base":
            player_continuity_followups = {
                "status": "not_run",
                "reason": "player_continuity chose BASE",
                "chosen": chosen_name,
                "map_scope_report": map_scope_block,
                "configs": {},
                "strict_reading": None,
            }
        else:
            chosen_policy = specs[
                chosen_name
            ].player_continuity_policy
            strict_name = f"{chosen_name}_strict"
            strict_spec = ConfigSpec(
                name=strict_name,
                family="player_continuity_followup",
                label=strict_name,
                half_life_days=None,
                season_policy=None,
                player_continuity_policy=(
                    player_form.PlayerContinuityPolicy(
                        scope=chosen_policy.scope,
                        roster_source="previous_match",
                    )
                ),
            )
            combo_name = f"{chosen_name}_x_era_d00"
            era_policy = (
                None
                if map_scope_choice_data is None
                else map_scope_choice_data["chosen_policy"]
            )
            followup_specs = [strict_spec]
            if era_policy is not None:
                followup_specs.append(
                    ConfigSpec(
                        name=combo_name,
                        family="player_continuity_followup",
                        label=combo_name,
                        half_life_days=None,
                        season_policy=None,
                        map_scope_policy=era_policy,
                        player_continuity_policy=(
                            player_form.PlayerContinuityPolicy(
                                scope=chosen_policy.scope,
                                roster_source=(
                                    chosen_policy.roster_source
                                ),
                            )
                        ),
                    )
                )
            followup_configs: dict[str, dict] = {}
            strict_delta = None
            map_scope_sha = (
                None
                if map_scope_report is None
                else map_scope_report.get("sha256")
            )
            for followup_spec in followup_specs:
                followup_fp = dict(fingerprint)
                followup_fp["followup_params"] = _params_dict(
                    followup_spec
                )
                followup_fp["map_scope_report_sha256"] = (
                    map_scope_sha
                )
                _ensure_checkpoint(
                    followup_spec,
                    checkpoint_dir=checkpoint_path,
                    fingerprint=followup_fp,
                    windows=windows,
                    eval_rows=eval_rows,
                    **shared_kwargs,
                )
                followup_ckpt = _load_checkpoint(
                    _checkpoint_path(
                        checkpoint_path, followup_spec.name
                    )
                )
                if followup_ckpt is None:
                    raise ValueError(
                        "missing checkpoint for config "
                        f"{followup_spec.name!r}"
                    )
                _assert_same_v_rows(
                    _checkpoint_keys(checkpoints["base"]),
                    _checkpoint_keys(followup_ckpt),
                    followup_spec.name,
                )
                checkpoints[followup_spec.name] = followup_ckpt
                vs_base = _config_metrics_report(
                    followup_ckpt,
                    base_checkpoint,
                    subset_masks,
                    draws_by_subset,
                    windows,
                )
                vs_chosen = _config_metrics_report(
                    followup_ckpt,
                    checkpoints[chosen_name],
                    subset_masks,
                    draws_by_subset,
                    windows,
                )
                followup_configs[followup_spec.name] = {
                    "params": dict(followup_ckpt["params"]),
                    "primary": vs_base["primary"],
                    "delta_vs_base": vs_base["primary"][
                        "delta_vs_base"
                    ],
                    "delta_vs_chosen": vs_chosen["primary"][
                        "delta_vs_base"
                    ],
                    "metrics": vs_base["metrics"],
                }
                if followup_spec.name == strict_name:
                    strict_delta = vs_base["primary"][
                        "delta_vs_base"
                    ]
            if era_policy is None:
                followup_configs[combo_name] = {
                    "status": "not_run",
                    "reason": "map scope chose BASE",
                }
            chosen_delta = config_reports[chosen_name][
                "primary"
            ]["delta_vs_base"]
            strict_reading = (
                _player_continuity_strict_reading(
                    strict_delta["point"],
                    chosen_delta["point"],
                )
            )
            player_continuity_followups = {
                "status": "run",
                "reason": None,
                "chosen": chosen_name,
                "map_scope_report": map_scope_block,
                "configs": followup_configs,
                "strict_reading": strict_reading,
            }
    window_count = len(windows)
    caveats = dict(CAVEATS)
    caveats["winners_curse"] = _winners_curse_caveat(
        {
            family: sum(
                1
                for entry in family_report["curve"]
                if entry["config"] != "base"
            )
            for family, family_report in family_reports.items()
        }
    )
    caveats["holdout_cost"] = _holdout_cost_caveat(
        scored_years, warmup_years
    )
    if "elo_season" in family_reports:
        caveats.update(ELO_SEASON_CAVEATS)
    if "half_life" in family_reports:
        caveats.update(HALF_LIFE_CAVEATS)
    if "map_scope" in family_reports:
        caveats.update(MAP_SCOPE_CAVEATS)
    if "roster_churn" in family_reports:
        caveats.update(ROSTER_CHURN_CAVEATS)
    if "churn_elo" in family_reports:
        caveats.update(CHURN_ELO_CAVEATS)
    if "player_continuity" in family_reports:
        caveats.update(PLAYER_CONTINUITY_CAVEATS)
    if "l2_lambda" in family_reports:
        caveats.update(L2_LAMBDA_CAVEATS)
    report = {
        "schema_version": SCHEMA_VERSION,
        "git_head": str(git_head),
        "tune_end": tune_end,
        "inputs": normalized_inputs,
        "protocol": _protocol_block(
            form_name,
            half_life_grid,
            elo_policy_grid,
            tune_end,
            eval_start,
            int(refit_days),
            final_refit_days,
            guarded_refit_days,
            runtime_guard_seconds,
            bool(runtime_guard_enabled),
            bootstrap_draws,
            seed,
            subset_offsets,
            subset_descriptions,
            map_scope_grid=map_scope_grid,
            roster_churn_grid=roster_churn_grid,
            churn_elo_grid=churn_elo_grid,
            player_continuity_grid=player_continuity_grid,
            l2_lambda_grid=(
                l2_lambda_grid if record_detail else None
            ),
        ),
        "truncation": {
            **truncation_counts,
            "cutoff": tune_end,
            "excluded_maps": excluded_maps,
        },
        "windows": {
            "count": int(window_count),
            "starts": [
                window.start.strftime("%Y-%m-%d")
                for window in windows
            ],
            "ends": [
                window.end.strftime("%Y-%m-%d")
                for window in windows
            ],
            "refit_days": int(final_refit_days),
            "runtime_guard": dict(guard),
        },
        "validation_set": {
            "n_rows": len(eval_rows),
            "n_matches": int(
                eval_rows[asof.MATCH_ID_COL].nunique()
            ),
            "n_windows": int(window_count),
            "subsets": {
                name: int(mask.sum())
                for name, mask in subset_masks.items()
            },
        },
        "configs": config_reports,
        "families": family_reports,
        "combined": combined_report,
        "combined_three_family": combined_three_report,
        "roster_churn_followups": roster_followups,
        "churn_elo_followups": churn_elo_followups,
        "player_continuity_followups": (
            player_continuity_followups
        ),
        "caveats": caveats,
        "total_runtime_seconds": float(
            time.perf_counter() - total_start
        ),
    }
    if (
        "roster_churn" in family_reports
        or "churn_elo" in family_reports
    ):
        report["identity_overrides"] = {
            "path": identity_overrides_path,
            "sha256": identity_overrides_sha256,
            "n_player_id_overrides": len(roster_overrides),
        }
    if "churn_elo" in family_reports:
        report["roster_churn_report"] = roster_churn_data
        event_values = roster_churn.season_opener_churn_events(
            matches_df, pms_df, roster_overrides
        )
        report["churn_elo_events"] = _churn_elo_event_summary(
            matches_df, event_values
        )
    return report


def validate_eval_start(eval_start: str) -> str:
    """Validate the ``--eval-start`` date against ``TUNE_END``.

    Args:
        eval_start: The raw first-window start date string.

    Returns:
        ``eval_start`` unchanged when it parses and is strictly before
        :data:`TUNE_END`.

    Raises:
        ValueError: If ``eval_start`` cannot be parsed by
            ``utils.asof.parse_query_date`` or is not strictly before
            :data:`TUNE_END`.
    """
    parsed = asof.parse_query_date(eval_start)
    tune_end_ts = asof.parse_query_date(TUNE_END)
    if not parsed < tune_end_ts:
        raise ValueError(
            f"--eval-start {eval_start!r} must be strictly before "
            f"TUNE_END {TUNE_END!r}"
        )
    return str(eval_start)


def _sha256_file(path: Path) -> str:
    """Return the hex sha256 digest of a file's bytes.

    Args:
        path: The file path to read.

    Returns:
        The lowercase hex sha256 digest of the whole file.

    Raises:
        FileNotFoundError: If the file does not exist.
        OSError: If the file cannot be opened or read.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_inputs_sha256(
    output_dir: str | Path, version: str
) -> dict[str, str]:
    """Hash every input file a CV run reads.

    Covers ``<output_dir>/<version>/{matches,maps,labels,
    player_map_stats,veto_actions,team_identities}.parquet`` and the
    repository-root ``config.json``.

    Args:
        output_dir: The parent directory holding the version
            subdirectory.
        version: The dataset version subdirectory name.

    Returns:
        A dict mapping each input's path string (e.g.
        ``data/world_multi/matches.parquet``, ``config.json``) to its
        sha256 hex digest.

    Raises:
        FileNotFoundError: If any input file is missing.
        OSError: If any input file cannot be read.
    """
    base_dir = Path(output_dir) / version
    result: dict[str, str] = {}
    for name in INPUT_TABLE_NAMES:
        path = base_dir / f"{name}.parquet"
        result[path.as_posix()] = _sha256_file(path)
    config_path = (
        Path(__file__).resolve().parents[1] / "config.json"
    )
    result["config.json"] = _sha256_file(config_path)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the temporal-policy CV command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (default
        ``world_multi``), ``output_dir`` (default ``data``),
        ``report_path`` (default ``None``), ``families`` (default
        ``half_life,elo_season``), ``bootstrap_draws`` (default 10000),
        ``seed`` (default 2026), ``checkpoint_dir`` (default ``None``),
        ``eval_start`` (default :data:`EVAL_START`), ``pin_refit_days``
        (``False`` unless ``--pin-refit-days`` is passed),
        ``prior_report`` (default ``None`` unless ``--prior-report`` is
        passed), ``map_scope_report`` (default ``None`` unless
        ``--map-scope-report`` is passed),
        ``roster_churn_report`` (default ``None`` unless
        ``--roster-churn-report`` is passed) and
        ``identity_overrides`` (default ``None`` unless
        ``--identity-overrides`` is passed).

    Raises:
        SystemExit: On invalid arguments (argparse's behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Pre-registered temporal-policy CV (M43.5a re-tune + "
            "M43.5c Elo season policy)."
        )
    )
    parser.add_argument("--version", default="world_multi")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--report-path", default=None)
    parser.add_argument(
        "--families", default="half_life,elo_season"
    )
    parser.add_argument("--eval-start", default=EVAL_START)
    parser.add_argument(
        "--pin-refit-days", action="store_true", default=False
    )
    parser.add_argument(
        "--bootstrap-draws",
        type=int,
        default=DEFAULT_BOOTSTRAP_DRAWS,
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED
    )
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--prior-report", default=None)
    parser.add_argument("--map-scope-report", default=None)
    parser.add_argument("--roster-churn-report", default=None)
    parser.add_argument("--identity-overrides", default=None)
    return parser.parse_args(argv)


def parse_families(text: str) -> tuple[str, ...]:
    """Parse and validate the comma-separated ``--families`` value.

    Args:
        text: The raw CLI string (e.g. ``"half_life,elo_season"``).

    Returns:
        A tuple of unique family names in input order.

    Raises:
        ValueError: If the string is empty or names an unknown family.
    """
    names = tuple(
        part.strip() for part in str(text).split(",") if part.strip()
    )
    if not names:
        raise ValueError("--families must be non-empty")
    for name in names:
        if name not in KNOWN_FAMILIES:
            raise ValueError(
                f"unknown family {name!r}; expected one of "
                f"{KNOWN_FAMILIES}"
            )
    return names


def resolve_report_path(
    report_path: str | Path | None,
    output_dir: str | Path,
    version: str,
) -> Path:
    """Resolve and validate the JSON report output path.

    Args:
        report_path: Explicit ``--report-path`` value or ``None`` for
            ``<output_dir>/<version>/temporal_policy_selection.json``.
        output_dir: The parent output directory.
        version: The dataset version subdirectory.

    Returns:
        The report path as a ``Path``.

    Raises:
        ValueError: If the filename ends in ``_model.json``.
    """
    if report_path is None:
        path = (
            Path(output_dir)
            / version
            / "temporal_policy_selection.json"
        )
    else:
        path = Path(report_path)
    if path.name.endswith("_model.json"):
        raise ValueError(
            f"report path {str(path)!r} must not end in '_model.json' "
            "(this driver writes no model artifacts)"
        )
    return path


def resolve_checkpoint_dir(
    checkpoint_dir: str | Path | None, report_path: Path
) -> Path:
    """Resolve the checkpoint directory for a report path.

    Args:
        checkpoint_dir: Explicit ``--checkpoint-dir`` value or ``None``.
        report_path: The resolved report JSON path.

    Returns:
        The explicit path, or ``<report-path>.d/`` when omitted.

    Raises:
        Nothing.
    """
    if checkpoint_dir is None:
        return Path(str(report_path) + ".d")
    return Path(checkpoint_dir)


def resolve_adopted_form_name() -> str:
    """Return the adopted model form name after asserting the D3 form.

    Args:
        Nothing.

    Returns:
        ``models._shared.ADOPTED_MODEL_FORM`` (``m48_sep_wide``).

    Raises:
        ValueError: If the adopted form is not ``m48_sep_wide``.
    """
    adopted = str(_shared.ADOPTED_MODEL_FORM)
    if adopted != EXPECTED_FORM:
        raise ValueError(
            f"adopted model form is {adopted!r}; expected "
            f"{EXPECTED_FORM!r} (stop and report)"
        )
    return adopted


def _git_head() -> str:
    """Return the current git HEAD hash for the fingerprint.

    Args:
        Nothing.

    Returns:
        The stripped ``git rev-parse HEAD`` stdout, or ``"unknown"`` if
        git is unavailable or the command fails.

    Raises:
        Nothing.
    """
    repo_root = Path(__file__).resolve().parents[1]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the temporal-policy CV and write the JSON report.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If arguments, ``--eval-start`` (invalid or not
            before ``TUNE_END``), the report path, the A4 report-path
            safety rule (a non-default ``--eval-start`` without an
            explicit ``--report-path``), the map-scope CLI safety rules
            (explicit report path, existing prior report, new report
            path, distinct checkpoint dir), the roster-churn CLI safety
            rules (exactly that family, explicit non-existing report
            path, existing map-scope report and identity-overrides
            file, distinct checkpoint dir, and no new flags without
            roster_churn), the churn-Elo CLI rules (exactly that
            family, explicit non-existing report path, existing
            map-scope/roster-churn/identity reports, 152 chosen BASE,
            distinct checkpoint dirs), the player-continuity CLI
            rules (exactly that family, explicit non-existing
            report path, existing map-scope report, distinct
            checkpoint dir, and no identity-overrides or
            roster-churn-report) or the adopted form are invalid.
        FileNotFoundError / KeyError / ValueError: On missing or
            malformed tables or a failed run (propagated).
    """
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s %(levelname)s %(name)s: %(message)s"
        ),
    )
    args = parse_args(argv)
    families = parse_families(args.families)
    eval_start = validate_eval_start(args.eval_start)
    if eval_start != EVAL_START and args.report_path is None:
        raise ValueError(
            "a non-default --eval-start requires an explicit "
            "--report-path, so task 147's provisional report is kept"
        )
    output_dir = Path(args.output_dir)
    report_path = resolve_report_path(
        args.report_path, output_dir, args.version
    )
    checkpoint_dir = resolve_checkpoint_dir(
        args.checkpoint_dir, report_path
    )
    if (
        args.identity_overrides is not None
    ) and (
        "roster_churn" not in families
        and "churn_elo" not in families
    ):
        raise ValueError(
            "--identity-overrides requires "
            "--families roster_churn or churn_elo"
        )
    if (
        args.map_scope_report is not None
    ) and (
        "roster_churn" not in families
        and "churn_elo" not in families
        and "player_continuity" not in families
    ):
        raise ValueError(
            "--map-scope-report requires --families roster_churn, "
            "churn_elo or player_continuity"
        )
    if (
        args.roster_churn_report is not None
        and "churn_elo" not in families
    ):
        raise ValueError(
            "--roster-churn-report requires --families churn_elo"
        )
    map_scope_report_data = None
    roster_churn_report_data = None
    roster_overrides = ()
    identity_overrides_sha256 = None
    identity_overrides_path = None
    if "roster_churn" in families:
        if families != ("roster_churn",):
            raise ValueError(
                "roster_churn must be the only requested family"
            )
        if args.report_path is None:
            raise ValueError(
                "roster_churn requires an explicit --report-path"
            )
        if report_path.exists():
            raise ValueError(
                f"report path {str(report_path)!r} already exists; "
                "refusing to overwrite a prior report"
            )
        if args.map_scope_report is None:
            raise ValueError(
                "roster_churn requires --map-scope-report"
            )
        if args.identity_overrides is None:
            raise ValueError(
                "roster_churn requires --identity-overrides"
            )
        map_scope_path = Path(args.map_scope_report)
        if not map_scope_path.exists():
            raise ValueError(
                f"--map-scope-report {str(map_scope_path)!r} does "
                "not exist"
            )
        identity_path = Path(args.identity_overrides)
        if not identity_path.exists():
            raise ValueError(
                f"--identity-overrides {str(identity_path)!r} does "
                "not exist"
            )
        map_scope_checkpoint = Path(str(map_scope_path) + ".d")
        if (
            checkpoint_dir.resolve()
            == map_scope_checkpoint.resolve()
        ):
            raise ValueError(
                "roster_churn checkpoint dir must differ from "
                "<map-scope-report>.d "
                f"({str(map_scope_checkpoint)!r})"
            )
        map_scope_report_data = {
            "path": str(map_scope_path),
            "sha256": _sha256_file(map_scope_path),
            "report": json.loads(map_scope_path.read_text()),
        }
        loaded_overrides = load_overrides(identity_path)
        roster_overrides = tuple(
            (key[0], key[1], tuple(entry["player_ids"]))
            for key, entry in sorted(loaded_overrides.items())
            if entry.get("player_ids") is not None
        )
        identity_overrides_sha256 = _sha256_file(identity_path)
        identity_overrides_path = str(identity_path)
    if "churn_elo" in families:
        if families != ("churn_elo",):
            raise ValueError(
                "churn_elo must be the only requested family"
            )
        if args.report_path is None:
            raise ValueError(
                "churn_elo requires an explicit --report-path"
            )
        if report_path.exists():
            raise ValueError(
                f"report path {str(report_path)!r} already exists; "
                "refusing to overwrite a prior report"
            )
        if args.map_scope_report is None:
            raise ValueError(
                "churn_elo requires --map-scope-report"
            )
        if args.roster_churn_report is None:
            raise ValueError(
                "churn_elo requires --roster-churn-report"
            )
        if args.identity_overrides is None:
            raise ValueError(
                "churn_elo requires --identity-overrides"
            )
        map_scope_path = Path(args.map_scope_report)
        if not map_scope_path.exists():
            raise ValueError(
                f"--map-scope-report {str(map_scope_path)!r} does "
                "not exist"
            )
        roster_churn_path = Path(args.roster_churn_report)
        if not roster_churn_path.exists():
            raise ValueError(
                "--roster-churn-report "
                f"{str(roster_churn_path)!r} does not exist"
            )
        identity_path = Path(args.identity_overrides)
        if not identity_path.exists():
            raise ValueError(
                f"--identity-overrides {str(identity_path)!r} does "
                "not exist"
            )
        roster_parsed = json.loads(roster_churn_path.read_text())
        try:
            chosen_config = str(
                roster_parsed["families"]["roster_churn"][
                    "chosen"
                ]["config"]
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "roster-churn report is missing the chosen config: "
                f"{exc}"
            ) from exc
        if chosen_config != "base":
            raise ValueError(
                "pre-registered \u00d7 152-chosen follow-up not "
                "implemented; stop"
            )
        map_scope_checkpoint = Path(str(map_scope_path) + ".d")
        roster_churn_checkpoint = Path(
            str(roster_churn_path) + ".d"
        )
        for label, checkpoint in (
            ("map-scope", map_scope_checkpoint),
            ("roster-churn", roster_churn_checkpoint),
        ):
            if checkpoint_dir.resolve() == checkpoint.resolve():
                raise ValueError(
                    "churn_elo checkpoint dir must differ from "
                    f"<{label}-report>.d ({str(checkpoint)!r})"
                )
        map_scope_report_data = {
            "path": str(map_scope_path),
            "sha256": _sha256_file(map_scope_path),
            "report": json.loads(map_scope_path.read_text()),
        }
        roster_churn_report_data = {
            "path": str(roster_churn_path),
            "sha256": _sha256_file(roster_churn_path),
            "report": roster_parsed,
        }
        loaded_overrides = load_overrides(identity_path)
        roster_overrides = tuple(
            (key[0], key[1], tuple(entry["player_ids"]))
            for key, entry in sorted(loaded_overrides.items())
            if entry.get("player_ids") is not None
        )
        identity_overrides_sha256 = _sha256_file(identity_path)
        identity_overrides_path = str(identity_path)
    if "player_continuity" in families:
        if families != ("player_continuity",):
            raise ValueError(
                "player_continuity must be the only requested "
                "family"
            )
        if args.report_path is None:
            raise ValueError(
                "player_continuity requires an explicit "
                "--report-path"
            )
        if report_path.exists():
            raise ValueError(
                f"report path {str(report_path)!r} already exists; "
                "refusing to overwrite a prior report"
            )
        if args.map_scope_report is None:
            raise ValueError(
                "player_continuity requires --map-scope-report"
            )
        map_scope_path = Path(args.map_scope_report)
        if not map_scope_path.exists():
            raise ValueError(
                f"--map-scope-report {str(map_scope_path)!r} does "
                "not exist"
            )
        if args.identity_overrides is not None:
            raise ValueError(
                "--identity-overrides cannot be combined with "
                "--families player_continuity"
            )
        if args.roster_churn_report is not None:
            raise ValueError(
                "--roster-churn-report cannot be combined with "
                "--families player_continuity"
            )
        map_scope_checkpoint = Path(str(map_scope_path) + ".d")
        if (
            checkpoint_dir.resolve()
            == map_scope_checkpoint.resolve()
        ):
            raise ValueError(
                "player_continuity checkpoint dir must differ "
                "from <map-scope-report>.d "
                f"({str(map_scope_checkpoint)!r})"
            )
        map_scope_report_data = {
            "path": str(map_scope_path),
            "sha256": _sha256_file(map_scope_path),
            "report": json.loads(map_scope_path.read_text()),
        }
    if "map_scope" in families:
        if args.report_path is None:
            raise ValueError(
                "map_scope requires an explicit --report-path"
            )
        if args.prior_report is None:
            raise ValueError("map_scope requires --prior-report")
        prior_path = Path(args.prior_report)
        if not prior_path.exists():
            raise ValueError(
                f"--prior-report {str(prior_path)!r} does not exist"
            )
        if report_path.exists():
            raise ValueError(
                f"report path {str(report_path)!r} already exists; "
                "refusing to overwrite a prior report"
            )
        prior_checkpoint = Path(str(prior_path) + ".d")
        if checkpoint_dir.resolve() == prior_checkpoint.resolve():
            raise ValueError(
                "map_scope checkpoint dir must differ from "
                f"<prior-report>.d ({str(prior_checkpoint)!r})"
            )
    prior_report_data = None
    if args.prior_report is not None:
        prior_path = Path(args.prior_report)
        if not prior_path.exists():
            raise ValueError(
                f"--prior-report {str(prior_path)!r} does not exist"
            )
        prior_report_data = {
            "path": str(prior_path),
            "sha256": _sha256_file(prior_path),
            "report": json.loads(prior_path.read_text()),
        }
    form_name = resolve_adopted_form_name()
    inputs_sha256 = compute_inputs_sha256(
        output_dir, args.version
    )
    tables = load_tables(output_dir, args.version)
    report = run_tune(
        tables,
        form_name=form_name,
        families=families,
        eval_start=eval_start,
        runtime_guard_enabled=not bool(args.pin_refit_days),
        bootstrap_draws=int(args.bootstrap_draws),
        seed=int(args.seed),
        inputs_sha256=inputs_sha256,
        checkpoint_dir=checkpoint_dir,
        git_head=_git_head(),
        prior_report=prior_report_data,
        roster_churn_grid=ROSTER_CHURN_GRID,
        churn_elo_grid=CHURN_ELO_GRID,
        player_continuity_grid=PLAYER_CONTINUITY_GRID,
        roster_overrides=roster_overrides,
        identity_overrides_sha256=identity_overrides_sha256,
        identity_overrides_path=identity_overrides_path,
        map_scope_report=map_scope_report_data,
        roster_churn_report=roster_churn_report_data,
    )
    safe_report = _sanitize_json(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n"
    )
    logger.info(
        "temporal policy report written to %s (total %.1fs)",
        report_path,
        float(report["total_runtime_seconds"]),
    )
    for family, family_report in report["families"].items():
        chosen = family_report["chosen"]
        rule = family_report["rule"]
        logger.info(
            "%s: raw_argmin=%s chosen=%s (%s) delta=%.6g SE=%.6g",
            family,
            family_report["raw_argmin"]["label"],
            chosen["label"],
            chosen["note"],
            rule["delta_point"],
            rule["se"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
