"""Tests for config (map pool + era, roadmap M0).

Follows the style of tests/test_cache.py: pytest, tmp_path, no live
network.
"""

import json
import re
from datetime import date
from pathlib import Path

import pytest

from utils import config
from utils.config import Config, ConfigError, Era, load_config, normalize_map_name

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CONFIG = REPO_ROOT / "config.json"

# The retired 2026-abyss pool (Sunset in, Pearl out), used by the tmp
# base_config_data() eras and every historical assertion.
ABYSS_ERA_POOL = (
    "Abyss", "Ascent", "Haven", "Lotus", "Split", "Summit", "Sunset"
)

# The pool live from 2027-01-01 (M53): Pearl replaces Sunset.
EXPECTED_ACTIVE_POOL = (
    "Abyss", "Ascent", "Haven", "Lotus", "Pearl", "Split", "Summit"
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def base_config_data():
    """A minimal valid config dict (two non-overlapping eras)."""
    return {
        "region": "emea",
        "active_era": "2026-abyss",
        "eras": [
            {
                "name": "2026-s1",
                "start": "2026-04-01",
                "end": "2026-07-15",
                "map_pool": ["Ascent", "Breeze", "Fracture", "Haven", "Lotus", "Pearl", "Split"],
            },
            {
                "name": "2026-abyss",
                "start": "2026-07-15",
                "end": None,
                "map_pool": list(ABYSS_ERA_POOL),
            },
        ],
        "event_urls": [
            "https://www.vlr.gg/event/matches/2976/vct-2026-emea-stage-2/?group=completed",
        ],
    }


def write_json(tmp_path, data, filename="config.json"):
    path = tmp_path / filename
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# The real config.json
# --------------------------------------------------------------------------


def test_real_config_loads():
    cfg = load_config()
    assert cfg.region == "emea"
    assert cfg.active_era.name == "2027-kickoff-pearl"
    assert cfg.active_era.map_pool == EXPECTED_ACTIVE_POOL
    assert len(cfg.event_urls) == 2
    assert all(u.startswith("https://www.vlr.gg/event/") for u in cfg.event_urls)


def test_module_level_active_matches_real_config():
    assert config.ACTIVE.region == "emea"
    assert config.ACTIVE.active_era.map_pool == EXPECTED_ACTIVE_POOL
    assert config.ACTIVE.active_era.name == "2027-kickoff-pearl"


def test_active_is_lazy_and_cached(monkeypatch):
    # ACTIVE must not be computed at import time: a corrupt config.json
    # would otherwise abort `import config` and break collection of this
    # very test file. It should load once, on first access, then cache.
    calls = []
    real_load = config.load_config

    def counting(*args, **kwargs):
        calls.append(1)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(config, "load_config", counting)
    monkeypatch.setattr(config, "_ACTIVE", None)

    assert config.ACTIVE.region == "emea"
    assert len(calls) == 1
    assert config.ACTIVE.region == "emea"
    assert len(calls) == 1


def test_real_config_eras_and_rotation():
    # The 2023-2026 window straddles real pool rotations; each era must
    # exist so every match date resolves to its pool. The two 2023 eras
    # come from M47c veto evidence, the pre-2026 eras from veto evidence
    # (M43c2 for the five originals, M47b for the
    # world_multi/tier2-derived boundaries and pools), 2026-s1-pre from
    # M47.1a Masters Santiago evidence plus M47b's earlier start, and the
    # four 2026 Stage eras are otherwise unchanged.
    cfg = load_config()
    assert len(cfg.eras) == 17
    pools = {e.name: e.map_pool for e in cfg.eras}
    assert pools["2023-lockin"] == (
        "Ascent", "Fracture", "Haven", "Icebox", "Lotus", "Pearl",
        "Split"
    )
    assert pools["2023-league-bind"] == (
        "Ascent", "Bind", "Fracture", "Haven", "Lotus", "Pearl",
        "Split"
    )
    assert pools["2024-s1"] == (
        "Ascent", "Bind", "Breeze", "Icebox", "Lotus", "Split", "Sunset"
    )
    assert pools["2024-s2-haven"] == (
        "Ascent", "Bind", "Haven", "Icebox", "Lotus", "Split", "Sunset"
    )
    assert pools["2024-s2-abyss"] == (
        "Abyss", "Ascent", "Bind", "Haven", "Icebox", "Lotus", "Sunset"
    )
    assert pools["2025-kickoff"] == (
        "Abyss", "Bind", "Fracture", "Haven", "Lotus", "Pearl", "Split"
    )
    assert pools["2025-s1-fracture"] == (
        "Ascent", "Fracture", "Haven", "Icebox", "Lotus", "Pearl", "Split"
    )
    assert pools["2025-toronto"] == (
        "Ascent", "Haven", "Icebox", "Lotus", "Pearl", "Split", "Sunset"
    )
    assert pools["2025-s2-bind"] == (
        "Ascent", "Bind", "Corrode", "Haven", "Icebox", "Lotus", "Sunset"
    )
    assert pools["2025-champions"] == (
        "Abyss", "Ascent", "Bind", "Corrode", "Haven", "Lotus", "Sunset"
    )
    assert pools["2025-offseason"] == (
        "Abyss", "Bind", "Corrode", "Haven", "Pearl", "Split", "Sunset"
    )
    assert pools["2026-s1-pre"] == (
        "Abyss", "Bind", "Breeze", "Corrode", "Haven", "Pearl", "Split"
    )
    assert pools["2026-s1-bind"] == (
        "Bind", "Breeze", "Fracture", "Haven", "Lotus", "Pearl", "Split"
    )
    assert pools["2026-s1-ascent"] == (
        "Ascent", "Breeze", "Fracture", "Haven", "Lotus", "Pearl", "Split"
    )
    assert pools["2026-s2-breeze"] == (
        "Ascent", "Breeze", "Haven", "Lotus", "Split", "Summit", "Sunset"
    )
    assert pools["2026-abyss"] == ABYSS_ERA_POOL
    assert pools["2027-kickoff-pearl"] == EXPECTED_ACTIVE_POOL
    by_name = {e.name: e for e in cfg.eras}
    assert by_name["2026-abyss"].end == date(2027, 1, 1)
    assert by_name["2027-kickoff-pearl"].end is None


# --------------------------------------------------------------------------
# normalize_map_name
# --------------------------------------------------------------------------


def test_normalize_map_name_case_and_whitespace():
    assert normalize_map_name("sunset") == "Sunset"
    assert normalize_map_name("SUNSET") == "Sunset"
    assert normalize_map_name("  abyss ") == "Abyss"
    assert normalize_map_name("  sPlIt  ") == "Split"
    assert normalize_map_name("\tpearl\n") == "Pearl"


# --------------------------------------------------------------------------
# is_active_map / contains_map
# --------------------------------------------------------------------------


def test_is_active_map(monkeypatch):
    cfg = load_config()

    class FakeDate(date):
        _today = None

        @classmethod
        def today(cls):
            return cls._today

    monkeypatch.setattr(config, "date", FakeDate)

    FakeDate._today = FakeDate(2026, 12, 31)  # last day of 2026-abyss
    assert cfg.is_active_map("Breeze") is False
    assert cfg.is_active_map("abyss") is True
    assert cfg.is_active_map("ABYSS") is True
    assert cfg.is_active_map(" sunset ") is True
    assert cfg.is_active_map("Pearl") is False

    FakeDate._today = FakeDate(2027, 1, 1)  # 2027-kickoff-pearl
    assert cfg.is_active_map("Pearl") is True
    assert cfg.is_active_map("Sunset") is False
    assert cfg.is_active_map("Breeze") is False


def test_contains_map_normalises():
    era = Era(name="e", start=date(2026, 1, 1), end=None, map_pool=("Sunset", "Abyss"))
    assert era.contains_map("sunset") is True
    assert era.contains_map("  ABYSS ") is True
    assert era.contains_map("Breeze") is False


# --------------------------------------------------------------------------
# era_as_of
# --------------------------------------------------------------------------


def test_era_as_of_inside_window():
    cfg = load_config()
    assert cfg.era_as_of(date(2026, 4, 1)).name == "2026-s1-bind"
    assert cfg.era_as_of(date(2026, 5, 1)).name == "2026-s1-bind"
    assert cfg.era_as_of(date(2026, 5, 7)).name == "2026-s1-ascent"
    assert cfg.era_as_of(date(2026, 7, 15)).name == "2026-s2-breeze"
    assert cfg.era_as_of(date(2026, 8, 16)).name == "2026-s2-breeze"
    assert cfg.era_as_of(date(2026, 8, 17)).name == "2026-abyss"
    assert cfg.era_as_of(date(2026, 8, 23)).name == "2026-abyss"
    assert cfg.era_as_of(date(2026, 12, 31)).name == "2026-abyss"
    assert cfg.era_as_of(date(2027, 1, 1)).name == "2027-kickoff-pearl"
    assert cfg.era_as_of(date(2027, 1, 11)).name == "2027-kickoff-pearl"


def test_era_as_of_2027_kickoff_swaps_pearl_for_sunset():
    # M53: the 2027 Kickoff pool brings Pearl in and drops Sunset.
    cfg = load_config()
    new = cfg.era_as_of(date(2027, 1, 11))
    old = cfg.era_as_of(date(2026, 12, 31))
    assert new.contains_map("Pearl") is True
    assert new.contains_map("Sunset") is False
    assert old.contains_map("Sunset") is True
    assert old.contains_map("Pearl") is False
    removed = set(old.map_pool) - set(new.map_pool)
    added = set(new.map_pool) - set(old.map_pool)
    assert removed == {"Sunset"}
    assert added == {"Pearl"}


def test_era_as_of_raises_outside_window():
    cfg = load_config()
    # The earliest era (2023-lockin, from the 2023 LOCK//IN evidence)
    # starts 2023-02-13, so dates before it are out of window and that
    # day is not. 2024-02-15 falls in the last 2023 era, whose window
    # runs up to the unchanged 2024-s1 start (2024-02-16).
    with pytest.raises(ConfigError):
        cfg.era_as_of(date(2023, 2, 12))
    assert cfg.era_as_of(date(2023, 2, 13)).name == "2023-lockin"
    assert cfg.era_as_of(date(2024, 2, 15)).name == "2023-league-bind"
    assert cfg.era_as_of(date(2024, 2, 16)).name == "2024-s1"


def test_era_as_of_2023_boundaries():
    # Each new 2023 era start resolves to that era and the day before
    # resolves to the previous one; 2023-04-29 is the first observed
    # date of the Bind pool.
    cfg = load_config()
    with pytest.raises(ConfigError):
        cfg.era_as_of(date(2023, 2, 12))
    assert cfg.era_as_of(date(2023, 2, 13)).name == "2023-lockin"
    assert cfg.era_as_of(date(2023, 4, 28)).name == "2023-lockin"
    assert cfg.era_as_of(date(2023, 4, 29)).name == "2023-league-bind"
    assert cfg.era_as_of(date(2024, 2, 15)).name == "2023-league-bind"
    assert cfg.era_as_of(date(2024, 2, 16)).name == "2024-s1"


def test_era_as_of_new_2024_2025_boundaries():
    # Each pre-2026 era boundary resolves to the era whose window
    # contains it (half-open [start, end)), and the 2026 boundaries are
    # unchanged. M47b moved several boundaries to the first observed
    # world_multi/tier2 match date of the new pool.
    cfg = load_config()
    assert cfg.era_as_of(date(2024, 4, 3)).name == "2024-s1"
    assert cfg.era_as_of(date(2024, 6, 24)).name == "2024-s1"
    assert cfg.era_as_of(date(2024, 6, 25)).name == "2024-s2-haven"
    assert cfg.era_as_of(date(2024, 7, 14)).name == "2024-s2-haven"
    assert cfg.era_as_of(date(2024, 7, 15)).name == "2024-s2-abyss"
    assert cfg.era_as_of(date(2025, 1, 10)).name == "2024-s2-abyss"
    assert cfg.era_as_of(date(2025, 1, 11)).name == "2025-kickoff"
    assert cfg.era_as_of(date(2025, 3, 12)).name == "2025-kickoff"
    assert cfg.era_as_of(date(2025, 3, 13)).name == "2025-s1-fracture"
    assert cfg.era_as_of(date(2025, 3, 25)).name == "2025-s1-fracture"
    assert cfg.era_as_of(date(2025, 3, 26)).name == "2025-s1-fracture"
    assert cfg.era_as_of(date(2025, 6, 6)).name == "2025-s1-fracture"
    assert cfg.era_as_of(date(2025, 6, 7)).name == "2025-toronto"
    assert cfg.era_as_of(date(2025, 7, 2)).name == "2025-toronto"
    assert cfg.era_as_of(date(2025, 7, 3)).name == "2025-s2-bind"
    assert cfg.era_as_of(date(2025, 7, 15)).name == "2025-s2-bind"
    assert cfg.era_as_of(date(2025, 7, 16)).name == "2025-s2-bind"
    assert cfg.era_as_of(date(2025, 9, 11)).name == "2025-s2-bind"
    assert cfg.era_as_of(date(2025, 9, 12)).name == "2025-champions"
    assert cfg.era_as_of(date(2025, 11, 3)).name == "2025-champions"
    assert cfg.era_as_of(date(2025, 11, 4)).name == "2025-offseason"
    assert cfg.era_as_of(date(2026, 1, 8)).name == "2025-offseason"
    assert cfg.era_as_of(date(2026, 1, 9)).name == "2026-s1-pre"
    assert cfg.era_as_of(date(2026, 2, 27)).name == "2026-s1-pre"
    assert cfg.era_as_of(date(2026, 2, 28)).name == "2026-s1-pre"
    assert cfg.era_as_of(date(2026, 3, 30)).name == "2026-s1-pre"
    assert cfg.era_as_of(date(2026, 3, 31)).name == "2026-s1-bind"
    assert cfg.era_as_of(date(2026, 4, 1)).name == "2026-s1-bind"


def test_era_as_of_resolves_fixture_date_to_breeze_pool():
    # The Stage 2 W1 fixture match is dated 2026-07-15 and its veto log
    # names a Breeze pool (no Abyss). era_as_of must agree with the fixture.
    cfg = load_config()
    era = cfg.era_as_of(date(2026, 7, 15))
    assert era.contains_map("Breeze") is True
    assert era.contains_map("Abyss") is False


def test_era_as_of_accepts_datetime():
    from datetime import datetime

    cfg = load_config()
    assert cfg.era_as_of(datetime(2026, 8, 23, 11, 0, 0)).name == "2026-abyss"


# --------------------------------------------------------------------------
# Validation rules — one ConfigError case per rule (temp JSON files)
# --------------------------------------------------------------------------


def test_error_missing_required_key(tmp_path):
    data = base_config_data()
    del data["region"]
    with pytest.raises(ConfigError, match="region"):
        load_config(write_json(tmp_path, data))


def test_error_eras_empty(tmp_path):
    data = base_config_data()
    data["eras"] = []
    with pytest.raises(ConfigError, match="eras"):
        load_config(write_json(tmp_path, data))


def test_error_duplicate_map_after_normalisation(tmp_path):
    data = base_config_data()
    data["eras"][1]["map_pool"] = ["Abyss", "abyss", "Ascent", "Haven", "Lotus", "Split", "Summit"]
    with pytest.raises(ConfigError, match="duplicate map"):
        load_config(write_json(tmp_path, data))


def test_error_non_string_map_pool_entry(tmp_path):
    # A stray null from a trailing comma must not be coerced into a pool
    # containing a phantom map named "None".
    data = base_config_data()
    data["eras"][1]["map_pool"] = [
        "Abyss", None, "Ascent", "Haven", "Lotus", "Split", "Summit"
    ]
    with pytest.raises(ConfigError, match="must be a string"):
        load_config(write_json(tmp_path, data))


def test_error_nested_list_map_pool_entry(tmp_path):
    data = base_config_data()
    data["eras"][1]["map_pool"] = [
        "Abyss", ["Ascent"], "Haven", "Lotus", "Split", "Summit", "Sunset"
    ]
    with pytest.raises(ConfigError, match="must be a string"):
        load_config(write_json(tmp_path, data))


def test_error_empty_map_pool(tmp_path):
    data = base_config_data()
    data["eras"][0]["map_pool"] = []
    with pytest.raises(ConfigError, match="map_pool"):
        load_config(write_json(tmp_path, data))


def test_error_bad_start_date(tmp_path):
    data = base_config_data()
    data["eras"][0]["start"] = "not-a-date"
    with pytest.raises(ConfigError, match="start"):
        load_config(write_json(tmp_path, data))


def test_error_bad_end_date(tmp_path):
    data = base_config_data()
    data["eras"][0]["end"] = "2026/07/15"
    with pytest.raises(ConfigError, match="end"):
        load_config(write_json(tmp_path, data))


def test_error_end_not_after_start(tmp_path):
    data = base_config_data()
    data["eras"][1]["end"] = "2026-07-15"  # equal to start
    with pytest.raises(ConfigError, match="strictly after"):
        load_config(write_json(tmp_path, data))


def test_error_overlapping_eras(tmp_path):
    data = base_config_data()
    data["eras"][0]["end"] = "2026-08-01"  # overlaps 2026-abyss (starts 2026-07-15)
    with pytest.raises(ConfigError, match="overlap"):
        load_config(write_json(tmp_path, data))


def test_error_gap_between_eras(tmp_path):
    # A hole between era windows must fail at load time, not later when a
    # match date lands in it and era_as_of has no answer.
    data = base_config_data()
    data["eras"][1]["start"] = "2026-07-20"  # previous era ends 2026-07-15
    with pytest.raises(ConfigError, match="gap"):
        load_config(write_json(tmp_path, data))


def test_error_two_open_ended_eras(tmp_path):
    # Rule 4: at most one era open-ended. Caught by the ordering rule — the
    # first open-ended era is not last, so its window would swallow the
    # following one.
    data = base_config_data()
    data["eras"][0]["end"] = None
    with pytest.raises(ConfigError, match="open-ended"):
        load_config(write_json(tmp_path, data))


def test_error_active_era_unknown(tmp_path):
    data = base_config_data()
    data["active_era"] = "2026-nonexistent"
    with pytest.raises(ConfigError, match="active_era"):
        load_config(write_json(tmp_path, data))


def test_error_active_era_not_current(tmp_path):
    # Rule 5 (as_of): active_era must cover the as_of date, not merely name
    # an existing era: a stale pointer would silently answer from a retired
    # pool after a rotation.
    data = base_config_data()
    data["active_era"] = "2026-s1"  # past era; 2026-abyss covers 2026-08-23
    with pytest.raises(ConfigError, match="does not cover"):
        load_config(write_json(tmp_path, data), as_of=date(2026, 8, 23))


def test_error_no_era_covers_as_of(tmp_path):
    data = base_config_data()
    data["eras"][1]["end"] = "2026-08-01"  # bounded in the past; as_of uncovered
    with pytest.raises(ConfigError, match="no era covers"):
        load_config(write_json(tmp_path, data), as_of=date(2026, 8, 23))


def test_error_event_urls_empty(tmp_path):
    data = base_config_data()
    data["event_urls"] = []
    with pytest.raises(ConfigError, match="event_urls"):
        load_config(write_json(tmp_path, data))


def test_error_event_url_not_vlr(tmp_path):
    data = base_config_data()
    data["event_urls"] = ["https://example.com/event/matches/1/foo"]
    with pytest.raises(ConfigError, match="vlr.gg"):
        load_config(write_json(tmp_path, data))


def test_error_duplicate_event_url(tmp_path):
    data = base_config_data()
    url = "https://www.vlr.gg/event/matches/2976/vct-2026-emea-stage-2/?group=completed"
    data["event_urls"] = [url, url]
    with pytest.raises(ConfigError, match="duplicate event_urls"):
        load_config(write_json(tmp_path, data))


def test_error_event_url_substring_not_enough(tmp_path):
    # "/event/" anywhere in the string is not enough — the URL must start
    # with the https://www.vlr.gg/event/ prefix.
    data = base_config_data()
    data["event_urls"] = ["https://www.vlr.gg/eventmatches/../event/x"]
    with pytest.raises(ConfigError, match="vlr.gg"):
        load_config(write_json(tmp_path, data))


# --------------------------------------------------------------------------
# fixture_event_urls (P17, rule 7) — optional, same per-entry rules
# --------------------------------------------------------------------------


def test_fixture_event_urls_absent_defaults_empty(tmp_path):
    # The key is optional: a config written before P17 must still load,
    # with fixture_event_urls == ().
    cfg = load_config(write_json(tmp_path, base_config_data()))
    assert cfg.fixture_event_urls == ()


def test_fixture_event_urls_empty_list_gives_empty(tmp_path):
    # An explicit empty list is the off-season state and is valid.
    data = base_config_data()
    data["fixture_event_urls"] = []
    cfg = load_config(write_json(tmp_path, data))
    assert cfg.fixture_event_urls == ()


def test_fixture_event_urls_preserved_in_order(tmp_path):
    data = base_config_data()
    data["fixture_event_urls"] = [
        (
            "https://www.vlr.gg/event/matches/2976/vct-2026-emea-stage-2/"
            "?group=upcoming"
        ),
        (
            "https://www.vlr.gg/event/matches/2863/vct-2026-emea-stage-1/"
            "?group=upcoming"
        ),
    ]
    cfg = load_config(write_json(tmp_path, data))
    assert cfg.fixture_event_urls == tuple(data["fixture_event_urls"])


def test_error_fixture_event_url_not_vlr(tmp_path):
    data = base_config_data()
    data["fixture_event_urls"] = ["https://example.com/event/matches/1/foo"]
    with pytest.raises(ConfigError, match="vlr.gg"):
        load_config(write_json(tmp_path, data))


def test_error_duplicate_fixture_event_url(tmp_path):
    data = base_config_data()
    url = (
        "https://www.vlr.gg/event/matches/2976/vct-2026-emea-stage-2/"
        "?group=upcoming"
    )
    data["fixture_event_urls"] = [url, url]
    with pytest.raises(ConfigError, match="duplicate fixture_event_urls"):
        load_config(write_json(tmp_path, data))


def test_error_fixture_event_urls_not_list(tmp_path):
    data = base_config_data()
    data["fixture_event_urls"] = (
        "https://www.vlr.gg/event/matches/2976/?group=upcoming"
    )
    with pytest.raises(ConfigError, match="fixture_event_urls"):
        load_config(write_json(tmp_path, data))


# --------------------------------------------------------------------------
# history_event_urls (M43c D1) — optional, same per-entry rules
# --------------------------------------------------------------------------


def test_history_event_urls_absent_defaults_empty(tmp_path):
    # The key is optional: a config written before M43c must still load
    # with history_event_urls == ().
    cfg = load_config(write_json(tmp_path, base_config_data()))
    assert cfg.history_event_urls == ()


def test_history_event_urls_preserved_in_order(tmp_path):
    data = base_config_data()
    data["history_event_urls"] = [
        (
            "https://www.vlr.gg/event/matches/1998/"
            "champions-tour-2024-emea-stage-1/?group=completed"
        ),
        (
            "https://www.vlr.gg/event/matches/2094/"
            "champions-tour-2024-emea-stage-2/?group=completed"
        ),
    ]
    cfg = load_config(write_json(tmp_path, data))
    assert cfg.history_event_urls == tuple(data["history_event_urls"])


def test_error_history_event_url_not_vlr(tmp_path):
    data = base_config_data()
    data["history_event_urls"] = ["https://example.com/event/matches/1/foo"]
    with pytest.raises(ConfigError, match="vlr.gg"):
        load_config(write_json(tmp_path, data))


def test_error_duplicate_history_event_url(tmp_path):
    data = base_config_data()
    url = (
        "https://www.vlr.gg/event/matches/1998/"
        "champions-tour-2024-emea-stage-1/?group=completed"
    )
    data["history_event_urls"] = [url, url]
    with pytest.raises(ConfigError, match="duplicate history_event_urls"):
        load_config(write_json(tmp_path, data))


def test_real_config_loads_history_event_urls():
    cfg = load_config()
    assert len(cfg.history_event_urls) == 4
    assert all(
        u.startswith("https://www.vlr.gg/event/")
        for u in cfg.history_event_urls
    )
    assert all("group=completed" in u for u in cfg.history_event_urls)


# --------------------------------------------------------------------------
# dataset_scopes (M43c D3) — optional version -> from-date floor
# --------------------------------------------------------------------------


def test_dataset_scopes_absent_defaults_empty(tmp_path):
    # The key is optional: absent means every cached completed match is
    # materialised, i.e. the pre-M43c behaviour.
    cfg = load_config(write_json(tmp_path, base_config_data()))
    assert dict(cfg.dataset_scopes) == {}


def test_dataset_scopes_parsed(tmp_path):
    data = base_config_data()
    data["dataset_scopes"] = {"v1": {"from": "2026-04-01"}}
    cfg = load_config(write_json(tmp_path, data))
    assert dict(cfg.dataset_scopes) == {"v1": date(2026, 4, 1)}


def test_error_dataset_scopes_not_object(tmp_path):
    data = base_config_data()
    data["dataset_scopes"] = ["v1"]
    with pytest.raises(ConfigError, match="dataset_scopes"):
        load_config(write_json(tmp_path, data))


def test_error_dataset_scopes_empty_version_name(tmp_path):
    data = base_config_data()
    data["dataset_scopes"] = {"": {"from": "2026-04-01"}}
    with pytest.raises(ConfigError, match="non-empty"):
        load_config(write_json(tmp_path, data))


def test_error_dataset_scopes_entry_not_object(tmp_path):
    data = base_config_data()
    data["dataset_scopes"] = {"v1": "2026-04-01"}
    with pytest.raises(ConfigError, match="must be an object"):
        load_config(write_json(tmp_path, data))


def test_error_dataset_scopes_missing_from(tmp_path):
    data = base_config_data()
    data["dataset_scopes"] = {"v1": {}}
    with pytest.raises(ConfigError, match="from"):
        load_config(write_json(tmp_path, data))


def test_error_dataset_scopes_bad_from(tmp_path):
    data = base_config_data()
    data["dataset_scopes"] = {"v1": {"from": "not-a-date"}}
    with pytest.raises(ConfigError, match="from"):
        load_config(write_json(tmp_path, data))


def test_real_config_has_v1_scope():
    cfg = load_config()
    assert dict(cfg.dataset_scopes) == {"v1": date(2026, 4, 1)}


def test_real_config_loads_fixture_event_urls():
    cfg = load_config()
    assert len(cfg.fixture_event_urls) == 2
    assert all(
        u.startswith("https://www.vlr.gg/event/")
        for u in cfg.fixture_event_urls
    )
    assert all("group=upcoming" in u for u in cfg.fixture_event_urls)


def test_error_corrupt_json(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="read config"):
        load_config(path)


def test_valid_temp_config_loads(tmp_path):
    cfg = load_config(write_json(tmp_path, base_config_data()))
    assert cfg.region == "emea"
    assert cfg.active_era.name == "2026-abyss"
    assert cfg.active_era.map_pool == ABYSS_ERA_POOL
    assert cfg.eras[0].name == "2026-s1"


def test_load_config_skips_wall_clock_check_without_as_of(tmp_path):
    # The "covers today" check is opt-in via as_of: a config whose eras are
    # entirely in the past must still load, so an archived config can be
    # backtested and pre-registering the next rotation does not start
    # failing at a future midnight.
    data = base_config_data()
    data["eras"][1]["end"] = "2026-08-01"
    data["active_era"] = "2026-s1"
    cfg = load_config(write_json(tmp_path, data))
    assert cfg.era_as_of(date(2026, 5, 1)).name == "2026-s1"
    # Same file, validated against an uncovered date, fails cleanly.
    with pytest.raises(ConfigError, match="no era covers"):
        load_config(write_json(tmp_path, data), as_of=date(2026, 8, 23))


def test_load_config_as_of_valid_active_era(tmp_path):
    data = base_config_data()
    cfg = load_config(write_json(tmp_path, data), as_of=date(2026, 8, 23))
    assert cfg.active_era.name == "2026-abyss"


def test_load_config_as_of_rejects_non_date(tmp_path):
    data = base_config_data()
    with pytest.raises(ConfigError, match="as_of"):
        load_config(write_json(tmp_path, data), as_of="2026-08-23")


def test_error_unicode_decode(tmp_path):
    # A stray non-UTF-8 byte (editor saving UTF-16/Latin-1) must surface as
    # ConfigError, not a raw UnicodeDecodeError.
    path = tmp_path / "config.json"
    path.write_bytes(b'{"region": "emea",\xff}')
    with pytest.raises(ConfigError, match="read config"):
        load_config(path)


def test_era_as_of_none_raises_configerror():
    # Upcoming/TBD matches carry date=None; must be ConfigError, not TypeError.
    cfg = load_config()
    with pytest.raises(ConfigError, match="expects a date or datetime"):
        cfg.era_as_of(None)


def test_era_as_of_string_raises_configerror():
    cfg = load_config()
    with pytest.raises(ConfigError, match="expects a date or datetime"):
        cfg.era_as_of("2026-08-17")


def test_era_as_of_aware_datetime_uses_utc_date():
    # Era boundaries and Match.date are UTC calendar dates: an aware
    # datetime is converted to UTC before deciding its era.
    from datetime import datetime, timedelta, timezone

    cfg = load_config()
    # 23:30 CEST Aug 16 == 21:30 UTC Aug 16 -> still Breeze pool.
    late_evening_local = datetime(2026, 8, 16, 23, 30, tzinfo=timezone(timedelta(hours=2)))
    assert cfg.era_as_of(late_evening_local).name == "2026-s2-breeze"
    # 02:30 CEST Aug 17 == 00:30 UTC Aug 17 -> Abyss pool.
    early_local = datetime(2026, 8, 17, 2, 30, tzinfo=timezone(timedelta(hours=2)))
    assert cfg.era_as_of(early_local).name == "2026-abyss"
    # 00:30 at UTC+2 on 2027-01-01 == 22:30 UTC on 2026-12-31 -> old era.
    new_year_local = datetime(
        2027, 1, 1, 0, 30, tzinfo=timezone(timedelta(hours=2))
    )
    assert cfg.era_as_of(new_year_local).name == "2026-abyss"


def test_era_as_of_empty_eras_raises_configerror():
    # A directly-built Config with no eras must raise ConfigError from
    # era_as_of, not IndexError on self.eras[0].
    empty = Config(
        region="emea",
        eras=(),
        active_era=Era(name="2026-abyss", start=date(2026, 8, 17), end=None, map_pool=("Abyss",)),
        event_urls=(),
    )
    with pytest.raises(ConfigError, match="no eras configured"):
        empty.era_as_of(date(2026, 8, 23))


def test_normalize_map_name_rejects_non_string():
    # The read path must reject phantom names too: a missing scraped map
    # name must not become a map literally called "None".
    with pytest.raises(ConfigError, match="expects a string"):
        normalize_map_name(None)
    with pytest.raises(ConfigError, match="expects a string"):
        normalize_map_name(["Ascent"])


def test_is_active_map_tracks_rotation_across_midnight(monkeypatch, tmp_path):
    # A long-running process crossing a rotation must not keep answering
    # from the pool it started with: is_active_map derives the era covering
    # date.today() on every call instead of trusting the frozen active_era.
    data = base_config_data()
    cfg = load_config(write_json(tmp_path, data))

    class FakeDate(date):
        _today = None

        @classmethod
        def today(cls):
            return cls._today

    FakeDate._today = FakeDate(2026, 5, 1)  # inside 2026-s1 (no Abyss)
    monkeypatch.setattr(config, "date", FakeDate)
    assert cfg.is_active_map("Abyss") is False

    FakeDate._today = FakeDate(2026, 8, 23)  # inside 2026-abyss
    assert cfg.is_active_map("Abyss") is True


# --------------------------------------------------------------------------
# event_scopes (M47.1a, rule 10) — isolated dataset scopes
# --------------------------------------------------------------------------


def _scope_event(event_id=2863, name="VCT 2026: EMEA Stage 1",
                 region="emea", slug="vct-2026-emea-stage-1"):
    """Build one valid raw scope-event dict for config tests.

    Args:
        event_id: Positive integer vlr.gg event id.
        name: Event name stored in the scope allowlist.
        region: One of the allowed scope region strings.
        slug: URL slug segment for the vlr.gg event-matches URL.

    Returns:
        A dict with the four required scope-event keys.

    Raises:
        Nothing.
    """
    return {
        "id": event_id,
        "name": name,
        "region": region,
        "url": (
            f"https://www.vlr.gg/event/matches/{event_id}/{slug}/"
            "?group=completed"
        ),
    }


def _config_with_scope(scope):
    """Return base config data carrying one ``world2026`` scope.

    Args:
        scope: Raw scope object to place under ``event_scopes``.

    Returns:
        A deep-enough copy of ``base_config_data()`` with
        ``event_scopes={"world2026": scope}``.

    Raises:
        Nothing.
    """
    data = base_config_data()
    data["event_scopes"] = {"world2026": scope}
    return data


def _valid_scope():
    """Build one valid raw scope object with a single event.

    Returns:
        A dict with ``cache_db`` and one valid ``events`` entry.

    Raises:
        Nothing.
    """
    return {
        "cache_db": "cache/vlr_cache_world2026.sqlite3",
        "events": [_scope_event()],
    }


def test_real_config_world2026_scope():
    # The shipped config declares world2026 with the 11 verified events
    # and the expected region counts.
    cfg = load_config()
    scope = cfg.event_scopes["world2026"]
    assert scope.name == "world2026"
    assert scope.cache_db == (
        REPO_ROOT / "cache" / "vlr_cache_world2026.sqlite3"
    )
    assert len(scope.events) == 11
    counts = {}
    for event in scope.events:
        counts[event.region] = counts.get(event.region, 0) + 1
    assert counts == {
        "emea": 2,
        "americas": 2,
        "pacific": 2,
        "china": 2,
        "international": 3,
    }
    assert [e.id for e in scope.events] == [
        2863, 2976, 2860, 2977, 2775, 2776, 2864, 2978, 2760, 2765, 2766,
    ]


def test_real_config_world_scope():
    # The shipped config declares the rolling world scope with the same
    # 11 seed events as world2026 and its own cache, plus the registry
    # policy version; world2026 stays seed-only.
    cfg = load_config()
    world = cfg.event_scopes["world"]
    world2026 = cfg.event_scopes["world2026"]
    assert world.tracked_events_version == "world"
    assert world2026.tracked_events_version is None
    assert world.cache_db == REPO_ROOT / "cache" / "vlr_cache_world.sqlite3"
    assert world.cache_db != world2026.cache_db
    assert world.cache_db != (REPO_ROOT / "cache" / "vlr_cache.sqlite3")
    assert world.events == world2026.events


def test_real_config_tier2_scope():
    # M55b1: the tier-2 scope has 73 verified events in its own cache,
    # no registry policy, and only the four league regions.
    cfg = load_config()
    scope = cfg.event_scopes["tier2"]
    assert scope.name == "tier2"
    assert scope.cache_db == (
        REPO_ROOT / "cache" / "vlr_cache_tier2.sqlite3"
    )
    assert scope.tracked_events_version is None
    assert len(scope.events) == 73
    assert len({event.id for event in scope.events}) == 73
    regions = {event.region for event in scope.events}
    assert regions <= {"emea", "americas", "pacific", "china"}
    counts = {}
    for event in scope.events:
        counts[event.region] = counts.get(event.region, 0) + 1
    assert counts == {
        "emea": 29,
        "pacific": 22,
        "americas": 15,
        "china": 7,
    }
    for event in scope.events:
        assert event.url.startswith(
            f"https://www.vlr.gg/event/matches/{event.id}/"
        )
        assert event.url.endswith("/?series_id=all")
    assert [event.id for event in scope.events][:3] == [
        3105, 3059, 3063,
    ]
    assert scope.events[-1].id == 2648


# M55b1 D2: every configured tier-2 event id/slug comes from a plain
# tier=61 discovery page (never guessed); the fixtures are the trimmed
# a.event-item cards of the pages fetched in PLAN/BUILD.
TIER2_DISCOVERY_FIXTURES = (
    "tier2_events_tier61_p1.html",
    "tier2_events_tier61_p2.html",
)


def _fixture_event_hrefs():
    """Collect the (event_id, slug) pairs from the tier=61 fixtures.

    Args:
        Nothing (reads module-level fixture paths).

    Returns:
        A set of ``(int event id, str slug)`` tuples parsed from the
        ``a.event-item`` cards of every discovery fixture.

    Raises:
        AssertionError: If a fixture file is missing (hooked by the
            test, not this helper, so the error names the file).
    """
    pairs = set()
    for filename in TIER2_DISCOVERY_FIXTURES:
        html = (REPO_ROOT / "tests" / "fixtures" / filename).read_text(
            encoding="utf-8"
        )
        for href in re.findall(
            r'class="[^"]*event-item[^"]*"[^>]*href="([^"]+)"', html
        ):
            parts = [p for p in href.split("/") if p]
            if len(parts) >= 3 and parts[0] == "event":
                pairs.add((int(parts[1]), parts[2]))
    return pairs


def test_tier2_scope_events_in_discovery_fixtures():
    # Every configured tier-2 event id/slug appears as an a.event-item
    # href /event/<id>/<slug> in the tier=61 discovery fixtures.
    fixtures = REPO_ROOT / "tests" / "fixtures"
    for filename in TIER2_DISCOVERY_FIXTURES:
        assert (fixtures / filename).is_file(), filename
    hrefs = _fixture_event_hrefs()
    assert hrefs, "no event-item hrefs parsed from the fixtures"
    cfg = load_config()
    for event in cfg.event_scopes["tier2"].events:
        slug = event.url.split("?")[0].rstrip("/").split("/")[-1]
        assert (event.id, slug) in hrefs, (event.id, slug)


@pytest.mark.parametrize("bad", [1, "", "  ", ["world"]])
def test_error_event_scope_bad_tracked_events_version(tmp_path, bad):
    scope = _valid_scope()
    scope["tracked_events_version"] = bad
    with pytest.raises(ConfigError, match="tracked_events_version"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scope_unknown_key(tmp_path):
    scope = _valid_scope()
    scope["mystery"] = True
    with pytest.raises(ConfigError, match="unexpected"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_event_scopes_absent_defaults_empty(tmp_path):
    # The key is optional: configs written before M47.1a still load.
    cfg = load_config(write_json(tmp_path, base_config_data()))
    assert dict(cfg.event_scopes) == {}


def test_event_scopes_empty_object_gives_empty(tmp_path):
    data = base_config_data()
    data["event_scopes"] = {}
    cfg = load_config(write_json(tmp_path, data))
    assert dict(cfg.event_scopes) == {}


def test_event_scope_helpers(tmp_path):
    # Helper methods return the configured URLs, names and region map
    # in config order.
    data = _config_with_scope(_valid_scope())
    cfg = load_config(write_json(tmp_path, data))
    scope = cfg.event_scopes["world2026"]
    assert scope.event_urls() == (
        (
            "https://www.vlr.gg/event/matches/2863/"
            "vct-2026-emea-stage-1/?group=completed"
        ),
    )
    assert scope.event_names() == ("VCT 2026: EMEA Stage 1",)
    assert scope.region_by_event_name() == {
        "VCT 2026: EMEA Stage 1": "emea",
    }


@pytest.mark.parametrize("bad_name", ["", ".", "..", "bad/name", "-bad"])
def test_error_event_scope_bad_key(tmp_path, bad_name):
    data = base_config_data()
    data["event_scopes"] = {bad_name: _valid_scope()}
    with pytest.raises(ConfigError, match="event_scopes"):
        load_config(write_json(tmp_path, data))


def test_error_event_scope_collides_with_dataset_scopes(tmp_path):
    data = _config_with_scope(_valid_scope())
    data["dataset_scopes"] = {"world2026": {"from": "2026-04-01"}}
    with pytest.raises(ConfigError, match="dataset_scopes"):
        load_config(write_json(tmp_path, data))


def test_error_event_scope_cache_resolves_to_default(tmp_path):
    scope = _valid_scope()
    scope["cache_db"] = "./cache/../cache/vlr_cache.sqlite3"
    data = _config_with_scope(scope)
    with pytest.raises(ConfigError, match="default scrape cache"):
        load_config(write_json(tmp_path, data))


def test_error_event_scope_cache_db_absolute(tmp_path):
    scope = _valid_scope()
    scope["cache_db"] = "/tmp/abs_cache.sqlite3"
    data = _config_with_scope(scope)
    with pytest.raises(ConfigError, match="cache_db"):
        load_config(write_json(tmp_path, data))


def test_error_event_scope_shared_cache_db(tmp_path):
    data = base_config_data()
    scope_a = _valid_scope()
    scope_b = _valid_scope()
    scope_b["events"] = [
        _scope_event(
            event_id=2976,
            name="VCT 2026: EMEA Stage 2",
            slug="vct-2026-emea-stage-2",
        )
    ]
    data["event_scopes"] = {"a": scope_a, "b": scope_b}
    with pytest.raises(ConfigError, match="shares a database"):
        load_config(write_json(tmp_path, data))


def test_error_event_scope_missing_event_key(tmp_path):
    scope = _valid_scope()
    del scope["events"][0]["region"]
    with pytest.raises(ConfigError, match="region"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scope_extra_event_key(tmp_path):
    scope = _valid_scope()
    scope["events"][0]["extra"] = 1
    with pytest.raises(ConfigError, match="extra"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


@pytest.mark.parametrize("bad_id", [True, 0, -1, "2863", 1.5])
def test_error_event_scope_bad_id(tmp_path, bad_id):
    scope = _valid_scope()
    scope["events"][0]["id"] = bad_id
    with pytest.raises(ConfigError, match="id"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scope_unknown_region(tmp_path):
    scope = _valid_scope()
    scope["events"][0]["region"] = "europe"
    with pytest.raises(ConfigError, match="region"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scope_url_without_id(tmp_path):
    scope = _valid_scope()
    scope["events"][0]["url"] = (
        "https://www.vlr.gg/event/matches/9999/other/?group=completed"
    )
    with pytest.raises(ConfigError, match="url"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scope_url_not_vlr(tmp_path):
    scope = _valid_scope()
    scope["events"][0]["url"] = "https://example.com/event/matches/2863/x/"
    with pytest.raises(ConfigError, match="vlr.gg"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scope_duplicate_id(tmp_path):
    scope = _valid_scope()
    second = _scope_event(
        event_id=2863, name="Other", region="emea", slug="other-slug"
    )
    scope["events"].append(second)
    with pytest.raises(ConfigError, match="id duplicates"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scope_duplicate_name(tmp_path):
    scope = _valid_scope()
    second = _scope_event(
        event_id=2976, name="VCT 2026: EMEA Stage 1",
        region="emea", slug="vct-2026-emea-stage-2",
    )
    scope["events"].append(second)
    with pytest.raises(ConfigError, match="name duplicates"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scope_duplicate_url(tmp_path):
    # A URL containing both ids is the only way two distinct-id events
    # can share one URL while both pass the per-event id-in-URL rule.
    shared = (
        "https://www.vlr.gg/event/matches/2863/x/event/matches/2976/"
    )
    scope = _valid_scope()
    scope["events"][0]["url"] = shared
    second = _scope_event(
        event_id=2976, name="VCT 2026: EMEA Stage 2",
        region="emea", slug="vct-2026-emea-stage-2",
    )
    second["url"] = shared
    scope["events"].append(second)
    with pytest.raises(ConfigError, match="url duplicates"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scope_empty_events(tmp_path):
    scope = _valid_scope()
    scope["events"] = []
    with pytest.raises(ConfigError, match="events"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_error_event_scopes_not_object(tmp_path):
    data = base_config_data()
    data["event_scopes"] = []
    with pytest.raises(ConfigError, match="event_scopes"):
        load_config(write_json(tmp_path, data))


def test_event_scope_exclude_showmatches_defaults_false(tmp_path):
    # Absent exclude_showmatches means False, and the shipped scopes
    # all keep the default.
    data = _config_with_scope(_valid_scope())
    cfg = load_config(write_json(tmp_path, data))
    assert cfg.event_scopes["world2026"].exclude_showmatches is False
    real = load_config()
    for name in ("world2026", "world", "tier2"):
        assert real.event_scopes[name].exclude_showmatches is False


@pytest.mark.parametrize("value", [True, False])
def test_event_scope_exclude_showmatches_accepted(tmp_path, value):
    # A JSON boolean is accepted and stored as-is.
    scope = _valid_scope()
    scope["exclude_showmatches"] = value
    cfg = load_config(write_json(tmp_path, _config_with_scope(scope)))
    assert cfg.event_scopes["world2026"].exclude_showmatches is value


@pytest.mark.parametrize("bad", [1, 0, "true", "false", None])
def test_error_event_scope_bad_exclude_showmatches(tmp_path, bad):
    # Non-boolean values (ints, strings, null) raise ConfigError.
    scope = _valid_scope()
    scope["exclude_showmatches"] = bad
    with pytest.raises(ConfigError, match="exclude_showmatches"):
        load_config(write_json(tmp_path, _config_with_scope(scope)))


def test_real_config_world_multi_scope():
    # M47a/M47c: the shipped world_multi scope holds 55 verified events
    # (10 new 2023 VCT events prepended on the 45 2024-2026 events), is
    # static (no registry policy), opts into showmatch exclusion, and
    # reuses the world events and the four EMEA history URLs verbatim.
    cfg = load_config()
    scope = cfg.event_scopes["world_multi"]
    assert scope.name == "world_multi"
    assert scope.cache_db == (
        REPO_ROOT / "cache" / "vlr_cache_world_multi.sqlite3"
    )
    assert scope.tracked_events_version is None
    assert scope.exclude_showmatches is True
    assert len(scope.events) == 55
    assert len({event.id for event in scope.events}) == 55
    counts = {}
    for event in scope.events:
        counts[event.region] = counts.get(event.region, 0) + 1
    assert counts == {
        "emea": 11,
        "americas": 11,
        "pacific": 11,
        "china": 10,
        "international": 12,
    }
    world_events = cfg.event_scopes["world"].events
    assert scope.events[-11:] == world_events
    assert [e.id for e in scope.events[:10]] == [
        1188, 1191, 1190, 1189, 1664, 1494, 1658, 1660, 1659, 1657,
    ]
    assert scope.events[0].name == (
        "Champions Tour 2023: LOCK//IN S\u00e3o Paulo"
    )
    assert [e.id for e in scope.events[10:44]] == [
        1925, 1923, 1924, 1926, 1921, 1998, 2004, 2002, 2006, 1999, 2094,
        2095, 2005, 2096, 2097, 2276, 2274, 2277, 2275, 2281, 2380, 2347,
        2379, 2359, 2282, 2498, 2501, 2500, 2499, 2283, 2684, 2682, 2683,
        2685,
    ]
    history_ids = (1998, 2094, 2380, 2498)
    urls = {
        event.id: event.url for event in scope.events
        if event.id in history_ids
    }
    assert set(urls.values()) == set(cfg.history_event_urls)
