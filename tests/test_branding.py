"""Tests for the P39b presentation branding module (contract v5)."""

import json
import logging
from pathlib import Path

import pytest

from presentation import branding
from utils import color

REPO_ROOT = Path(__file__).resolve().parents[1]

# Every P39a extracted primary/secondary colour from the task-126
# report, plus the four D4 override colours and the extremes.
RAW_HEXES = (
    "#ce0037",
    "#e2012d",
    "#d2b984",
    "#ed3333",
    "#d9050f",
    "#c39109",
    "#02173a",
    "#04236d",
    "#c80e30",
    "#b4302e",
    "#f3aa36",
    "#184692",
    "#ef3c40",
    "#e1ab11",
    "#f83d0a",
    "#ef1a3a",
    "#ff198f",
    "#69acdd",
    "#ff5900",
    "#fd9d06",
    "#920c30",
    "#1031df",
    "#13ff00",
    "#e71d36",
    "#de2027",
    "#c8102e",
    "#01bab7",
    "#045ba4",
    "#eaba00",
    "#d70035",
    "#794afa",
    "#cc0000",
    "#e60012",
    "#781116",
    "#ffbf10",
    "#ffe500",
    "#1e64ff",
    "#e2231a",
    "#1e78c8",
    "#000000",
    "#ffffff",
    "#ffff00",
    "#0000ff",
)


def _identity(primary=None, secondary=None, tag=None, logo=None):
    """Build a synthetic TeamIdentity for clash-resolution tests.

    Args:
        primary: Raw primary hex string, or ``None``.
        secondary: Raw secondary hex string, or ``None``.
        tag: Team tag or ``None``.
        logo: Logo site path or ``None``.

    Returns:
        A frozen :class:`presentation.branding.TeamIdentity`.

    Raises:
        Nothing.
    """
    return branding.TeamIdentity(
        tag=tag, logo=logo, primary=primary, secondary=secondary
    )


def _write_json(path, obj):
    """Write ``obj`` to ``path`` as repo-style JSON.

    Args:
        path: The destination path.
        obj: The JSON-serializable object to write.

    Returns:
        None.

    Raises:
        OSError: If the file cannot be written.
    """
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _load_overrides(tmp_path, doc):
    """Write an overrides document and load it via the public loader.

    Args:
        tmp_path: The pytest temporary directory.
        doc: The JSON-serializable overrides document.

    Returns:
        The validated mapping from
        :func:`presentation.branding.load_overrides_doc`.

    Raises:
        Nothing (the loader is fail-soft).
    """
    path = tmp_path / "overrides.json"
    _write_json(path, doc)
    return branding.load_overrides_doc(path)


def _palette(hex_):
    """Return a TeamColor dict for a raw hex colour via theme_pair.

    Args:
        hex_: A ``#rrggbb`` colour string.

    Returns:
        A ``{"light": ..., "dark": ...}`` dict.

    Raises:
        ValueError: If ``hex_`` is invalid.
    """
    light, dark = branding.theme_pair(hex_)
    return {"light": light, "dark": dark}


def test_luminance_bounds_derive_from_constants():
    # The luminance bounds are derived from the surface constants and
    # the clamp target, not hard-coded.
    floor_l = color.relative_luminance(
        color.hex_to_rgb(branding.LIGHT_SURFACE_FLOOR)
    )
    ceiling_l = color.relative_luminance(
        color.hex_to_rgb(branding.DARK_SURFACE_CEILING)
    )
    expected_light = (
        (floor_l + 0.05) / branding.CLAMP_TARGET_CONTRAST - 0.05
    )
    expected_dark = (
        branding.CLAMP_TARGET_CONTRAST * (ceiling_l + 0.05) - 0.05
    )
    assert branding.LIGHT_MAX_LUMINANCE == pytest.approx(expected_light)
    assert branding.DARK_MIN_LUMINANCE == pytest.approx(expected_dark)


def test_theme_pair_contrast_guarantees_on_all_table_colours():
    # Every P39a table colour, override and extreme clamps to >= 3:1
    # against the light floor/white and the dark ceiling/black.
    floor_rgb = color.hex_to_rgb(branding.LIGHT_SURFACE_FLOOR)
    ceiling_rgb = color.hex_to_rgb(branding.DARK_SURFACE_CEILING)
    white = color.hex_to_rgb("#ffffff")
    black = color.hex_to_rgb("#000000")
    for hex_ in RAW_HEXES:
        light, dark = branding.theme_pair(hex_)
        light_rgb = color.hex_to_rgb(light)
        dark_rgb = color.hex_to_rgb(dark)
        assert (
            color.contrast_ratio(light_rgb, floor_rgb)
            >= branding.MIN_CONTRAST
        )
        assert (
            color.contrast_ratio(light_rgb, white)
            >= branding.MIN_CONTRAST
        )
        assert (
            color.contrast_ratio(dark_rgb, ceiling_rgb)
            >= branding.MIN_CONTRAST
        )
        assert (
            color.contrast_ratio(dark_rgb, black)
            >= branding.MIN_CONTRAST
        )


def test_theme_pair_in_range_colour_is_unchanged():
    # A colour already inside both bounds (the neutral base) passes
    # through both clamps unchanged.
    assert branding.theme_pair(branding.NEUTRAL_BASE) == (
        branding.NEUTRAL_BASE,
        branding.NEUTRAL_BASE,
    )


def test_neutrals_meet_contrast_and_are_distinguishable():
    # The neutral base and the per-theme alternative each meet >= 3:1
    # against its surface envelope, and the two are separated by at
    # least the clash threshold so two colourless teams always resolve.
    floor_rgb = color.hex_to_rgb(branding.LIGHT_SURFACE_FLOOR)
    ceiling_rgb = color.hex_to_rgb(branding.DARK_SURFACE_CEILING)
    base_rgb = color.hex_to_rgb(branding.NEUTRAL_BASE)
    assert (
        color.contrast_ratio(base_rgb, floor_rgb)
        >= branding.MIN_CONTRAST
    )
    assert (
        color.contrast_ratio(base_rgb, ceiling_rgb)
        >= branding.MIN_CONTRAST
    )
    alt_light = color.hex_to_rgb(branding.NEUTRAL_ALT["light"])
    alt_dark = color.hex_to_rgb(branding.NEUTRAL_ALT["dark"])
    assert (
        color.contrast_ratio(alt_light, floor_rgb)
        >= branding.MIN_CONTRAST
    )
    assert (
        color.contrast_ratio(alt_dark, ceiling_rgb)
        >= branding.MIN_CONTRAST
    )
    base_pair = {"light": branding.NEUTRAL_BASE, "dark": branding.NEUTRAL_BASE}
    assert (
        branding.palette_delta(base_pair, branding.NEUTRAL_ALT)
        >= branding.CLASH_DELTA_E
    )


@pytest.mark.parametrize(
    ("hex_a", "hex_b"),
    [
        ("#e2012d", "#ef1a3a"),
        ("#ed3333", "#de2027"),
        ("#b4302e", "#e2231a"),
        ("#ed3333", "#f83d0a"),
    ],
)
def test_known_close_pairs_clash_and_resolve_by_rule_4(hex_a, hex_b):
    # The documented near-colour pairs clash and fall to rule 4 (B gets
    # the neutral alternative).
    ident_a = _identity(primary=hex_a)
    ident_b = _identity(primary=hex_b)
    assert (
        branding.palette_delta(_palette(hex_a), _palette(hex_b))
        < branding.CLASH_DELTA_E
    )
    color_a, color_b, rule = branding.resolve_pair_with_rule(
        ident_a, ident_b
    )
    assert rule == 4
    assert color_a == _palette(hex_a)
    assert color_b == {
        "light": branding.NEUTRAL_ALT["light"],
        "dark": branding.NEUTRAL_ALT["dark"],
    }


def test_t1_fut_and_100t_ns_resolve_to_exact_neutral_alt():
    # Exact rule-4 outputs pinned for the two canonical red pairs.
    for hex_a, hex_b in (("#e2012d", "#ef1a3a"), ("#ed3333", "#de2027")):
        _, color_b, rule = branding.resolve_pair_with_rule(
            _identity(primary=hex_a), _identity(primary=hex_b)
        )
        assert rule == 4
        assert color_b["light"] == "#2e2e2e"
        assert color_b["dark"] == "#d4d4d4"


def test_non_clash_pairs_keep_primaries():
    # LEVIATÁN vs a colourless team (delta 36.2) and KC vs NS do not
    # clash: both sides keep their primary palettes.
    lev = _identity(primary="#69acdd")
    colourless = _identity()
    color_a, color_b, rule = branding.resolve_pair_with_rule(
        lev, colourless
    )
    assert rule == 1
    assert color_a == _palette("#69acdd")
    assert color_b == {
        "light": branding.NEUTRAL_BASE,
        "dark": branding.NEUTRAL_BASE,
    }
    kc = _identity(primary="#1e64ff")
    ns = _identity(primary="#de2027")
    color_a, color_b, rule = branding.resolve_pair_with_rule(kc, ns)
    assert rule == 1
    assert color_a == _palette("#1e64ff")
    assert color_b == _palette("#de2027")


def test_rule_2_uses_b_secondary():
    # Team Heretics vs Barça: primaries clash, B's secondary is used.
    bar = _identity(primary="#eaba00", secondary="#d70035")
    here = _identity(primary="#e1ab11")
    color_a, color_b, rule = branding.resolve_pair_with_rule(here, bar)
    assert rule == 2
    assert color_a == _palette("#e1ab11")
    assert color_b == _palette("#d70035")


def test_rule_3_uses_a_secondary_and_swap_uses_rule_2():
    # Galatasaray (A) vs GAM (B) uses A's secondary (rule 3); swapping
    # orientation makes the same secondary B's, firing rule 2.
    gs = _identity(primary="#fd9d06", secondary="#920c30")
    gam = _identity(primary="#ffbf10")
    color_a, color_b, rule = branding.resolve_pair_with_rule(gs, gam)
    assert rule == 3
    assert color_a == _palette("#920c30")
    assert color_b == _palette("#ffbf10")
    color_a, color_b, rule = branding.resolve_pair_with_rule(gam, gs)
    assert rule == 2
    assert color_a == _palette("#ffbf10")
    assert color_b == _palette("#920c30")


def test_two_colourless_teams_resolve_to_base_and_alt():
    # Two colourless teams clash at delta 0 and split into base/alt.
    color_a, color_b, rule = branding.resolve_pair_with_rule(
        _identity(), _identity()
    )
    assert rule == 4
    assert color_a == {
        "light": branding.NEUTRAL_BASE,
        "dark": branding.NEUTRAL_BASE,
    }
    assert color_b == {
        "light": branding.NEUTRAL_ALT["light"],
        "dark": branding.NEUTRAL_ALT["dark"],
    }


def test_clash_threshold_is_strict(monkeypatch):
    # Exactly at the threshold is not a clash; one epsilon above clashes.
    ident_a = _identity(primary="#e1ab11")
    ident_b = _identity(primary="#ffbf10")
    delta = branding.palette_delta(
        _palette("#e1ab11"), _palette("#ffbf10")
    )
    monkeypatch.setattr(branding, "CLASH_DELTA_E", delta)
    _, _, rule = branding.resolve_pair_with_rule(ident_a, ident_b)
    assert rule == 1
    monkeypatch.setattr(branding, "CLASH_DELTA_E", delta + 1e-9)
    _, _, rule = branding.resolve_pair_with_rule(ident_a, ident_b)
    assert rule != 1


def test_overrides_apply_replace_force_null_and_emit_tag(tmp_path):
    # Hex overrides replace (lowercased); explicit null forces no
    # colour; absent keys keep extracted data; an override may name a
    # team absent from the branding doc (logo stays null).
    branding_doc = {
        "1": {"status": "ok", "tag": "ONE", "primary": "#ce0037",
              "secondary": "#c80e30"},
        "2": {"status": "ok", "tag": "TWO", "primary": "#ed3333",
              "secondary": "#c80e30"},
        "4": {"status": "ok", "tag": "OLD", "primary": "#b4302e"},
    }
    overrides = _load_overrides(
        tmp_path,
        {
            "schema_version": 1,
            "teams": {
                "1": {"reason": "r", "primary": "#00FF00"},
                "2": {"reason": "r", "primary": None},
                "3": {"reason": "r", "tag": "NEW", "primary": "#1E64FF"},
                "4": {"reason": "r", "tag": "TT"},
            },
        },
    )
    identities = branding.build_identities(
        branding_doc, overrides, logo_root=None
    )
    assert identities["1"].primary == "#00ff00"
    assert identities["1"].secondary == "#c80e30"
    assert identities["1"].tag == "ONE"
    assert identities["2"].primary is None
    assert identities["2"].secondary is None
    assert identities["3"].tag == "NEW"
    assert identities["3"].primary == "#1e64ff"
    assert identities["3"].logo is None
    assert identities["4"].tag == "TT"
    assert identities["4"].primary == "#b4302e"


def test_invalid_override_entries_warn_and_skip_while_siblings_apply(
    tmp_path, caplog
):
    # Each invalid entry warns naming the team id and is skipped while
    # valid siblings still apply.
    doc = {
        "schema_version": 1,
        "teams": {
            "ok": {"reason": "r", "tag": "OK"},
            "ok2": {"reason": "r", "primary": "#112233"},
            "unknown": {"reason": "r", "bogus": 1},
            "noreason": {"primary": "#445566"},
            "badhex": {"reason": "r", "primary": "#zzzzzz"},
            "emptytag": {"reason": "r", "tag": ""},
            "nulltag": {"reason": "r", "tag": None},
            "has space": {"reason": "r", "tag": "X"},
        },
    }
    with caplog.at_level(logging.WARNING):
        result = _load_overrides(tmp_path, doc)
    assert set(result) == {"ok", "ok2"}
    assert result["ok"]["tag"] == "OK"
    assert result["ok2"]["primary"] == "#112233"
    invalid_ids = (
        "unknown",
        "noreason",
        "badhex",
        "emptytag",
        "nulltag",
        "has space",
    )
    warnings = [
        rec.getMessage()
        for rec in caplog.records
        if rec.levelno == logging.WARNING
    ]
    assert len(warnings) == len(invalid_ids)
    for team_id in invalid_ids:
        assert any(team_id in msg for msg in warnings)


def test_overrides_file_level_failures_are_fail_soft(tmp_path, caplog):
    # Missing file -> INFO + {}; invalid JSON, wrong shape and wrong
    # schema_version -> one WARNING + {}.
    missing = tmp_path / "missing.json"
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert branding.load_overrides_doc(missing) == {}
    assert any(
        rec.levelno == logging.INFO and "not found" in rec.getMessage()
        for rec in caplog.records
    )
    assert not any(
        rec.levelno >= logging.WARNING for rec in caplog.records
    )

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert branding.load_overrides_doc(bad_json) == {}
    assert any(
        rec.levelno == logging.WARNING for rec in caplog.records
    )

    wrong_version = tmp_path / "v2.json"
    _write_json(
        wrong_version,
        {"schema_version": 2, "teams": {"1": {"reason": "r"}}},
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert branding.load_overrides_doc(wrong_version) == {}
    assert any(
        rec.levelno == logging.WARNING for rec in caplog.records
    )

    wrong_shape = tmp_path / "list.json"
    _write_json(wrong_shape, ["nope"])
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert branding.load_overrides_doc(wrong_shape) == {}
    assert any(
        rec.levelno == logging.WARNING for rec in caplog.records
    )


def test_branding_doc_file_level_failures_are_fail_soft(tmp_path, caplog):
    # Missing, invalid JSON and wrong-shape branding files each warn
    # once and yield an empty teams mapping.
    missing = tmp_path / "missing.json"
    with caplog.at_level(logging.WARNING):
        assert branding.load_branding_doc(missing) == {}
    assert any(
        "teams ship tag/logo null and neutral colours" in rec.getMessage()
        for rec in caplog.records
    )

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert branding.load_branding_doc(bad_json) == {}
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    wrong_shape = tmp_path / "shape.json"
    _write_json(wrong_shape, {"schema_version": 1, "teams": []})
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert branding.load_branding_doc(wrong_shape) == {}
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


def test_branding_doc_bad_fields_degrade_per_field(tmp_path, caplog):
    # A non-dict entry and bad field values never raise: fields become
    # None (invalid primary makes the team colourless, ignoring its
    # secondary) while valid fields survive.
    path = tmp_path / "branding.json"
    _write_json(
        path,
        {
            "schema_version": 1,
            "teams": {
                "1": "not-a-dict",
                "2": {
                    "status": "ok",
                    "tag": 123,
                    "primary": "#GGGGGG",
                    "secondary": "#ce0037",
                },
                "3": {
                    "status": "ok",
                    "tag": "OK",
                    "primary": "#CE0037",
                    "secondary": "#000000",
                },
            },
        },
    )
    with caplog.at_level(logging.WARNING):
        doc = branding.load_branding_doc(path)
    assert not any(
        rec.levelno >= logging.WARNING for rec in caplog.records
    )
    identities = branding.build_identities(doc, {}, logo_root=None)
    assert identities["1"] == branding.TeamIdentity(None, None, None, None)
    assert identities["2"] == branding.TeamIdentity(None, None, None, None)
    assert identities["3"].tag == "OK"
    assert identities["3"].primary == "#ce0037"
    assert identities["3"].secondary == "#000000"


def test_logo_rules_require_digit_id_ok_status_path_and_file(tmp_path):
    # Logo resolves only when every D5 condition holds; every failing
    # condition yields None.
    logo_root = tmp_path / "public"
    logos = logo_root / "logos"
    logos.mkdir(parents=True)
    (logos / "123.png").write_bytes(b"png")
    (logos / "abc.png").write_bytes(b"png")
    (logos / "999.png").write_bytes(b"png")
    branding_doc = {
        "123": {
            "status": "ok",
            "logo_path": "logos/123.png",
            "tag": "GOOD",
        },
        "abc": {"status": "ok", "logo_path": "logos/abc.png"},
        "124": {"status": "failed", "logo_path": "logos/124.png"},
        "125": {"status": "no_logo", "logo_path": "logos/125.png"},
        "126": {"status": "ok", "logo_path": "logos/999.png"},
        "127": {"status": "ok", "logo_path": "logos/127.png"},
    }
    identities = branding.build_identities(
        branding_doc, {}, logo_root=logo_root
    )
    assert identities["123"].logo == "/logos/123.png"
    assert identities["abc"].logo is None
    assert identities["124"].logo is None
    assert identities["125"].logo is None
    assert identities["126"].logo is None
    assert identities["127"].logo is None
    no_root = branding.build_identities(
        branding_doc, {}, logo_root=None
    )
    assert no_root["123"].logo is None


def test_apply_identities_does_not_mutate_is_idempotent_and_counts():
    # apply_identities brands fixtures and results, leaves inputs
    # untouched, is idempotent on its own output, and reports stats.
    identities = {
        "1": _identity(primary="#ce0037", tag="ONE", logo="/logos/1.png"),
        "2": _identity(primary="#1e64ff", tag="TWO"),
        "3": _identity(),
    }
    fixtures = [
        {
            "match_id": "m1",
            "team_a": {"id": "1", "name": "One"},
            "team_b": {"id": "2", "name": "Two"},
        }
    ]
    results = [
        {
            "match_id": "r1",
            "team_a": {"id": "2", "name": "Two"},
            "team_b": {"id": "4", "name": "Four"},
        }
    ]
    snapshot = json.dumps(
        {"fixtures": fixtures, "results": results}, sort_keys=True
    )
    new_fixtures, new_results, stats = branding.apply_identities(
        fixtures, results, identities
    )
    assert (
        json.dumps(
            {"fixtures": fixtures, "results": results}, sort_keys=True
        )
        == snapshot
    )
    assert new_fixtures[0]["team_a"] == {
        "id": "1",
        "name": "One",
        "tag": "ONE",
        "logo": "/logos/1.png",
        "color": _palette("#ce0037"),
    }
    assert new_fixtures[0]["team_b"]["color"] == _palette("#1e64ff")
    assert new_results[0]["team_a"]["color"] == _palette("#1e64ff")
    missing = new_results[0]["team_b"]
    assert missing["tag"] is None
    assert missing["logo"] is None
    assert missing["color"] == {
        "light": branding.NEUTRAL_BASE,
        "dark": branding.NEUTRAL_BASE,
    }
    assert stats == {
        "teams": 3,
        "branded": 2,
        "neutral": 1,
        "clashes": 0,
    }
    again_fixtures, again_results, _ = branding.apply_identities(
        new_fixtures, new_results, identities
    )
    assert again_fixtures == new_fixtures
    assert again_results == new_results


def test_apply_identities_counts_clash_records():
    # A clashing pair is counted once in stats["clashes"].
    identities = {
        "1": _identity(primary="#e2012d"),
        "2": _identity(primary="#ef1a3a"),
    }
    fixtures = [
        {
            "match_id": "m1",
            "team_a": {"id": "1", "name": "A"},
            "team_b": {"id": "2", "name": "B"},
        }
    ]
    _, _, stats = branding.apply_identities(fixtures, [], identities)
    assert stats["clashes"] == 1


def test_committed_overrides_file_loads_clean_with_six_entries(caplog):
    # The committed repo-root overrides file loads with zero warnings
    # and contains exactly the six documented D4 entries.
    path = REPO_ROOT / "team_branding_overrides.json"
    with caplog.at_level(logging.WARNING):
        loaded = branding.load_overrides_doc(path)
    assert not any(
        rec.levelno >= logging.WARNING for rec in caplog.records
    )
    expected_ids = {"2059", "8877", "11058", "474", "14", "7386"}
    assert set(loaded) == expected_ids
    assert loaded["2059"]["primary"] == "#ffe500"
    assert loaded["2059"]["name"] == "Team Vitality"
    assert loaded["8877"]["primary"] == "#1e64ff"
    assert loaded["8877"]["name"] == "Karmine Corp"
    assert loaded["11058"]["primary"] == "#e2231a"
    assert loaded["11058"]["name"] == "G2 Esports"
    assert loaded["474"]["primary"] == "#1e78c8"
    assert loaded["474"]["name"] == "Team Liquid"
    assert loaded["14"]["tag"] == "T1"
    assert loaded["14"]["name"] == "T1"
    assert loaded["7386"]["tag"] == "MIBR"
    assert loaded["7386"]["name"] == "MIBR"
    for entry in loaded.values():
        assert entry["reason"].strip() != ""
