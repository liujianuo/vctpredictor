"""Tests for the event discovery policy loader (roadmap P36).

Every test is offline. Validation-rule tests write a mutated copy of
the committed ``event_discovery.json`` to ``tmp_path`` and assert the
loader raises :class:`EventRegistryError` naming the file path.
"""

import copy
import json
from pathlib import Path

import pytest

from drivers import event_registry as er

_REPO_ROOT = Path(__file__).resolve().parents[1]
_COMMITTED = _REPO_ROOT / "event_discovery.json"


def _committed_raw() -> dict:
    """Return a fresh parsed copy of the committed policy JSON.

    Args:
        Nothing.

    Returns:
        The parsed policy JSON as a nested dict.

    Raises:
        OSError: If the committed policy file cannot be read.
        json.JSONDecodeError: If it is not valid JSON.
    """
    return json.loads(_COMMITTED.read_text(encoding="utf-8"))


def _write_raw(tmp_path: Path, raw) -> Path:
    """Write ``raw`` as JSON to ``tmp_path/event_discovery.json``.

    Args:
        tmp_path: The pytest temporary directory.
        raw: The JSON-serialisable object to write.

    Returns:
        The path of the written file.

    Raises:
        OSError: If the file cannot be written.
    """
    path = tmp_path / "event_discovery.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _write_and_load_error(tmp_path: Path, raw) -> er.EventRegistryError:
    """Write a mutated policy and return the loader's error.

    Args:
        tmp_path: The pytest temporary directory.
        raw: The mutated policy object.

    Returns:
        The raised :class:`EventRegistryError`.

    Raises:
        AssertionError: If the loader does not raise.
    """
    path = _write_raw(tmp_path, raw)
    with pytest.raises(er.EventRegistryError) as excinfo:
        er.load_policy(path)
    assert str(path) in str(excinfo.value)
    return excinfo.value


def _fresh() -> dict:
    """Return a fresh, mutable copy of the committed policy.

    Args:
        Nothing.

    Returns:
        A deep copy of the committed policy dict.

    Raises:
        Nothing expected; propagates :func:`_committed_raw` errors.
    """
    return copy.deepcopy(_committed_raw())


def test_committed_policy_loads():
    # The committed file loads with the expected rules, pinned events
    # and v1 region selection.
    policy = er.load_policy()
    assert policy.min_season == 2027
    assert policy.hub_url_template == "https://www.vlr.gg/vct-{season}"
    assert len(policy.rules) == 3
    assert policy.versions == {"v1": ("emea",)}
    assert [event.id for event in policy.pinned] == [2863, 2976]
    assert policy.deny_ids == ()
    assert policy.allow_ids == ()


def test_schema_version_must_be_1(tmp_path):
    # Any schema_version other than 1 is rejected.
    raw = _fresh()
    raw["schema_version"] = 2
    _write_and_load_error(tmp_path, raw)


def test_min_season_must_be_int_2024_or_later(tmp_path):
    # min_season rejects non-ints, bools and years below 2024.
    raw = _fresh()
    raw["min_season"] = "2027"
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["min_season"] = True
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["min_season"] = 2023
    _write_and_load_error(tmp_path, raw)


def test_hub_url_template_requires_season_placeholder(tmp_path):
    # A template without {season} is rejected.
    raw = _fresh()
    raw["hub_url_template"] = "https://www.vlr.gg/vct"
    _write_and_load_error(tmp_path, raw)


def test_hub_url_template_must_be_vlr(tmp_path):
    # A template pointing at another host is rejected.
    raw = _fresh()
    raw["hub_url_template"] = "https://example.com/vct-{season}"
    _write_and_load_error(tmp_path, raw)


def test_rule_pattern_must_compile(tmp_path):
    # A regex that fails to compile is rejected.
    raw = _fresh()
    raw["rules"][0]["pattern"] = "^VCT {season}: (unclosed$"
    _write_and_load_error(tmp_path, raw)


def test_rule_pattern_must_be_anchored(tmp_path):
    # A pattern without ^ and $ is rejected.
    raw = _fresh()
    raw["rules"][0]["pattern"] = "VCT {season}: EMEA Kickoff"
    _write_and_load_error(tmp_path, raw)


def test_rule_region_and_region_map_are_exclusive(tmp_path):
    # Setting both region and region_map is rejected.
    raw = _fresh()
    raw["rules"][0]["region"] = "emea"
    _write_and_load_error(tmp_path, raw)


def test_rule_requires_region_or_region_map(tmp_path):
    # A rule with neither region nor region_map is rejected.
    raw = _fresh()
    raw["rules"][1].pop("region")
    _write_and_load_error(tmp_path, raw)


def test_rule_region_map_requires_named_group(tmp_path):
    # region_map without a (?P<region>...) group is rejected.
    raw = _fresh()
    raw["rules"][1].pop("region")
    raw["rules"][1]["region_map"] = {"EMEA": "emea"}
    raw["rules"][1]["pattern"] = "^Valorant Masters .* {season}$"
    _write_and_load_error(tmp_path, raw)


def test_rule_fixed_region_pattern_may_not_have_group(tmp_path):
    # A fixed-region rule whose pattern captures region is rejected.
    raw = _fresh()
    raw["rules"][0].pop("region_map")
    raw["rules"][0]["region"] = "emea"
    _write_and_load_error(tmp_path, raw)


def test_rule_regions_must_be_scope_regions(tmp_path):
    # Both fixed regions and region_map values must be SCOPE_REGIONS.
    raw = _fresh()
    raw["rules"][1]["region"] = "mars"
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["rules"][0]["region_map"]["EMEA"] = "mars"
    _write_and_load_error(tmp_path, raw)


def test_rule_kind_must_be_allowed(tmp_path):
    # A kind outside the allowed set is rejected.
    raw = _fresh()
    raw["rules"][1]["kind"] = "cup"
    _write_and_load_error(tmp_path, raw)


def test_ids_must_be_positive_ints_without_bools(tmp_path):
    # Pinned, allow and deny ids reject zero, strings and booleans.
    raw = _fresh()
    raw["pinned"][0]["id"] = 0
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["allow_ids"].append({"id": True, "region": "emea", "kind": "other"})
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["deny_ids"].append("12")
    _write_and_load_error(tmp_path, raw)


def test_duplicate_ids_across_pinned_and_allow_rejected(tmp_path):
    # An allow id that is already pinned (or duplicated) is rejected.
    raw = _fresh()
    allow = {"id": 2863, "region": "emea", "kind": "regional"}
    raw["allow_ids"].append(allow)
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["allow_ids"].append(allow)
    raw["allow_ids"].append(dict(allow))
    _write_and_load_error(tmp_path, raw)


def test_deny_id_may_not_be_pinned(tmp_path):
    # A deny id that is also pinned is rejected.
    raw = _fresh()
    raw["deny_ids"].append(2863)
    _write_and_load_error(tmp_path, raw)


def test_pinned_slug_format(tmp_path):
    # A pinned slug outside ^[a-z0-9-]+$ is rejected.
    raw = _fresh()
    raw["pinned"][0]["slug"] = "VCT_2026_EMEA"
    _write_and_load_error(tmp_path, raw)


def test_versions_must_be_non_empty(tmp_path):
    # An empty versions mapping is rejected.
    raw = _fresh()
    raw["versions"] = {}
    _write_and_load_error(tmp_path, raw)


def test_versions_regions_must_be_non_empty_scope_regions(tmp_path):
    # Version regions must be a non-empty list of SCOPE_REGIONS.
    raw = _fresh()
    raw["versions"]["v1"]["regions"] = []
    _write_and_load_error(tmp_path, raw)
    raw = _fresh()
    raw["versions"]["v1"]["regions"] = ["mars"]
    _write_and_load_error(tmp_path, raw)


def test_unknown_top_level_key_rejected(tmp_path):
    # An unknown top-level key is rejected.
    raw = _fresh()
    raw["extra"] = 1
    _write_and_load_error(tmp_path, raw)


def test_missing_key_rejected(tmp_path):
    # A missing required top-level key is rejected.
    raw = _fresh()
    raw.pop("deny_ids")
    _write_and_load_error(tmp_path, raw)


def test_missing_file_and_bad_json_rejected(tmp_path):
    # A missing file and malformed JSON both raise with the path.
    missing = tmp_path / "nope.json"
    with pytest.raises(er.EventRegistryError) as excinfo:
        er.load_policy(missing)
    assert str(missing) in str(excinfo.value)
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(er.EventRegistryError) as excinfo:
        er.load_policy(bad)
    assert str(bad) in str(excinfo.value)
