"""Shared real-``data/v1`` availability skip-guard for the tests package.

The single home for the "bare table name + ``.parquet`` implied"
real-data guard convention (finding F4 in
``tasks/048-shared-real-data-fixture/plan.md``): test modules import
``_real_v1_available`` (and ``_REAL_V1_TABLES`` where they need the
bare 5-tuple for their own second purpose, e.g. the ``shutil.copy2``
loop in ``test_temperature_scaling.py``) instead of redefining the
guard locally. New test files that need real-``data/v1`` tests must
import these names from here, never redefine them.

Two families of files intentionally do **not** fully migrate to this
module and are called out so nobody re-derives the distinction:

- The five Convention-B files (``test_evaluate_bootstrap_intervals.py``,
  ``test_evaluate_veto_conditional_variance.py``,
  ``test_evaluate_reliability_diagrams.py``,
  ``test_stage_isolation.py``, ``test_veto_marginalized_series.py``)
  check full filenames *including non-parquet model artifacts* (e.g.
  ``ordinal_logit_model.json``) — a different contract from this
  module's bare-table-name one that needs a signature extension
  (a follow-up housekeeping item, out of scope for task 048).
- The four hybrid files (``test_proportional_odds.py``,
  ``test_granularity_ablation.py``,
  ``test_temperature_calibration.py``,
  ``test_temperature_scaling.py``) check the five parquet tables **and
  their own extra fitted-model artifact(s)**. They delegate the parquet
  half of their local ``_real_v1_available()`` to this module's helper
  (so the shared table check is defined in exactly one place) while
  keeping their local artifact checks, so their skip semantics are
  byte-for-byte unchanged.
"""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

# The five materialised parquet table names every real-v1 test
# ultimately depends on, as bare names (no ``.parquet`` extension) so
# callers can append the extension themselves — matching the historical
# per-file convention that ``test_temperature_scaling.py`` relies on
# when it copies each table file by name.
_REAL_V1_TABLES = (
    "matches", "maps", "labels", "splits", "player_map_stats",
    "team_identities",
)


def _real_v1_available(tables: Sequence[str] = _REAL_V1_TABLES) -> bool:
    """Report whether the materialised v1 tables exist on disk.

    The shared skip guard for the real-data tests: every named table
    must exist as ``data/v1/{name}.parquet`` (i.e. ``materialize.py``,
    ``labels.py`` and ``splits.py`` have been run against ``data/v1``).
    Files whose real-data tests additionally need fitted model
    artifacts compose this helper with their own extra file checks
    (see the module docstring).

    Args:
        tables: The bare table names to check, defaulting to the full
            five-table :data:`_REAL_V1_TABLES`. Callers needing only a
            subset (e.g. ``("matches", "maps")``) pass it explicitly.

    Returns:
        A bool: ``True`` iff every ``data/v1/{name}.parquet`` file for
        each name in ``tables`` exists.

    Raises:
        Nothing.
    """
    return all(Path(f"data/v1/{name}.parquet").exists() for name in tables)


def write_identity_table_1to1(version_dir, matches_df):
    """Write a 1:1 ``team_identities.parquet`` for a synthetic matches table.

    M43d2 test helper: every page maps to exactly one fresh identity and
    vice versa, so the feature key collapses to the raw page id and a
    re-keyed ``matches`` frame is byte-identical to the input. Writes one
    row per match side in M43b's ``_TABLE_COLUMNS`` order.

    Args:
        version_dir: The version directory to write into (e.g.
            ``tmp_path / "v1"``).
        matches_df: The raw page-id-keyed matches DataFrame (must carry
            ``match_id``, ``team1_id``, ``team1_name``, ``team2_id``,
            ``team2_name``).

    Returns:
        None.

    Raises:
        OSError: If the parquet file cannot be written.
    """
    rows = []
    seen: dict[str, str] = {}
    for _, row in matches_df.iterrows():
        for side, team_key in ((1, "team1"), (2, "team2")):
            team_id = str(row[f"{team_key}_id"])
            if team_id not in seen:
                seen[team_id] = f"identity-{team_id}"
            rows.append(
                {
                    "match_id": row["match_id"],
                    "side": side,
                    "team_id": row[f"{team_key}_id"],
                    "team_name": row[f"{team_key}_name"],
                    "team_identity_id": seen[team_id],
                    "decision": "new",
                    "retained": None,
                }
            )
    columns = (
        "match_id", "side", "team_id", "team_name",
        "team_identity_id", "decision", "retained",
    )
    pd.DataFrame(rows, columns=columns).to_parquet(
        Path(version_dir) / "team_identities.parquet", index=False
    )
