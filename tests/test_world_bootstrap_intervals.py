"""Slow real-world M52 interval smoke test.

Runs the real ``Predictor`` on the live ``data/world`` model-form
artifacts for one recorded Kickoff fixture and asserts the persisted
model-form bootstrap replicates auto-load into non-null, finite,
well-ordered per-map intervals. Skips cleanly when the replicate file
is absent (the D6 coverage-fail path).
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import pytest

from drivers import evaluate
from drivers.predict import Predictor
from utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
_WORLD_DIR = REPO_ROOT / "data" / "world"
_REQUIRED_FILES = (
    "matches.parquet",
    "maps.parquet",
    "labels.parquet",
    "splits.parquet",
    "player_map_stats.parquet",
    "team_identities.parquet",
    "ordinal_logit_model.json",
    "temperature_scaling_model.json",
    "model_form.json",
    "conditional_logit_ban_model.json",
    "conditional_logit_pick_model.json",
    "model_form_bootstrap_replicates.json",
)


def _real_world_replicates_available() -> bool:
    """Report whether the real world tables and replicate file exist.

    Args:
        Nothing.

    Returns:
        ``True`` iff every required ``data/world`` file (including the
        model-form replicate file) exists.

    Raises:
        Nothing.
    """
    return all((_WORLD_DIR / name).exists() for name in _REQUIRED_FILES)


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_world_replicates_available(),
    reason="real world model-form replicates not present",
)
# real world Predictor gives finite, well-ordered per-map intervals.
def test_real_world_kickoff_fixture_intervals_and_fingerprint():
    replicate_path = _WORLD_DIR / "model_form_bootstrap_replicates.json"
    document = json.loads(replicate_path.read_text(encoding="utf-8"))
    assert document["base_fingerprint"] == (
        evaluate.model_form_base_fingerprint(_WORLD_DIR)
    )
    cfg = load_config()
    scheduled_at = "2027-01-11T05:00:00"
    pool = list(
        cfg.era_as_of(datetime.fromisoformat(scheduled_at)).map_pool
    )
    predictor = Predictor(
        REPO_ROOT / "data", "world", n_samples=2, top_n=1
    )
    result = predictor.predict(
        "18299",
        "17",
        "Bo3",
        pool,
        "2026-12-21T23:04:35",
        event_name="VCT 2027: Pacific Kickoff",
        top_n=1,
    )
    assert result.per_map
    for entry in result.per_map:
        assert entry.interval_low is not None
        assert entry.interval_high is not None
        assert len(entry.interval_low) == 4
        assert len(entry.interval_high) == 4
        for low, high in zip(
            entry.interval_low, entry.interval_high
        ):
            assert math.isfinite(low) and math.isfinite(high)
            assert 0.0 <= low <= high <= 1.0
