"""Team identity resolution for the presentation artifact (P39b, v5).

Loads the P39a branding artifact ``data/<site>/team_branding.json`` and
the hand-edited repo-root ``team_branding_overrides.json``, turns them
into per-team identities (:class:`TeamIdentity`), clamps each colour per
theme against that theme's surface envelope, and resolves per-fixture
colour clashes by a fixed rule. The export (``drivers/export_predictions``)
and the rebrand driver (``drivers/rebrand_artifact``) are the only
callers; this module itself imports only the standard library,
``utils.color`` and ``presentation.contract``.

Contrast policy (D6)
--------------------

``LIGHT_SURFACE_FLOOR`` (``#f2f2f2``) is the lightest light-theme
surface the site may use, and ``DARK_SURFACE_CEILING`` (``#2a2a2a``) is
the brightest dark-theme surface. Every exported team colour is clamped
so its light variant keeps at least ``MIN_CONTRAST`` (3:1) against any
surface in the light envelope and its dark variant keeps at least 3:1
against any surface in the dark envelope. The clamp targets
``CLAMP_TARGET_CONTRAST`` (3.05) so 8-bit rounding cannot land under
3.0; the derived luminance bounds are computed at import from those
constants. A team with no usable colour gets the neutral gray pair.

**Team colour is never text.** It is only a swatch/bar/marker channel;
labels stay grayscale (P40).

Clash rule (D7)
---------------

Each team has a palette pair ``P`` (its primary clamped per theme, or
the neutral base when colourless) and optionally ``S`` (its secondary
clamped per theme). ``palette_delta(x, y)`` is the smaller of the two
CIE76 distances (one per theme), so the worst theme decides; a clash is
``palette_delta < CLASH_DELTA_E`` (strict, 30.0). On the real data the
near pairs sit at 3.0-24.99 (all same-hue reds/golds) and the next pair
is 36.2 (LEVIATÁN vs neutral MIBR), so 30 has at least 5 ΔE of headroom
on both sides; it catches T1/FUT, 100T/NS, TH/BAR, RRQ/GAM, 100T/NRG,
NS/NRG, NRG/T1 and TYLOO/G2 on the clamped values with the overrides
applied. Resolution, first match wins:

1. no clash between the primaries -> ``(A.P, B.P)``;
2. a non-clashing ``B.S`` against ``A.P`` -> ``(A.P, B.S)``;
3. a non-clashing ``A.S`` against ``B.P`` -> ``(A.S, B.P)``;
4. otherwise ``(A.P, N)``, where per theme ``N`` is whichever of
   ``NEUTRAL_BASE`` / ``NEUTRAL_ALT[theme]`` is farther in CIELAB L*
   from ``A.P[theme]`` (ties -> ``NEUTRAL_BASE``).

Overrides and loaders are fail-soft: missing or malformed files log a
single WARNING/INFO and yield no entries; an invalid override entry
logs one WARNING naming the team id and reason, and only that entry is
ignored. None of the loaders or identity builders raises for data
problems.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from presentation import contract
from utils import color

logger = logging.getLogger(__name__)

# Surface envelope constants (D6). P40 must keep every light surface at
# least as light as LIGHT_SURFACE_FLOOR and every dark surface at most
# as light as DARK_SURFACE_CEILING.
LIGHT_SURFACE_FLOOR = "#f2f2f2"
DARK_SURFACE_CEILING = "#2a2a2a"
MIN_CONTRAST = 3.0
CLAMP_TARGET_CONTRAST = 3.05

# Derived luminance bounds (computed at import from the constants).
LIGHT_MAX_LUMINANCE = (
    (
        color.relative_luminance(color.hex_to_rgb(LIGHT_SURFACE_FLOOR))
        + 0.05
    )
    / CLAMP_TARGET_CONTRAST
    - 0.05
)
DARK_MIN_LUMINANCE = (
    CLAMP_TARGET_CONTRAST
    * (
        color.relative_luminance(color.hex_to_rgb(DARK_SURFACE_CEILING))
        + 0.05
    )
    - 0.05
)

# Neutral grays: the base pair (contrast ~3.83 vs the light floor and
# ~3.34 vs the dark ceiling) and the clash alternative per theme.
NEUTRAL_BASE = "#7a7a7a"
NEUTRAL_ALT = {"light": "#2e2e2e", "dark": "#d4d4d4"}

# Clash threshold in CIE76 ΔE (D7).
CLASH_DELTA_E = 30.0

# Allowed keys of one override entry (D3).
_ALLOWED_OVERRIDE_KEYS = frozenset(
    {"name", "reason", "primary", "secondary", "tag"}
)

_DIGIT_TEAM_ID_RE = re.compile(r"^[0-9]+$")


@dataclass(frozen=True)
class TeamIdentity:
    """One team's resolved presentation identity (before clash rules).

    Attributes:
        tag: The short team tag, or ``None`` when unknown.
        logo: The site path ``"/logos/<id>.png"``, or ``None`` when no
            self-hosted logo is available.
        primary: The raw primary colour as lowercase ``#rrggbb``, or
            ``None`` when the team is colourless.
        secondary: The raw secondary colour as lowercase ``#rrggbb``,
            or ``None`` when absent/ignored (a colourless team's
            secondary is always ``None``).
    """

    tag: str | None
    logo: str | None
    primary: str | None
    secondary: str | None


# The identity used for a team id absent from the branding data.
_EMPTY_IDENTITY = TeamIdentity(
    tag=None, logo=None, primary=None, secondary=None
)


def _normalise_hex(value: object) -> str | None:
    """Return a lowercase ``#rrggbb`` string, or ``None`` when invalid.

    Args:
        value: The candidate colour value (normally a string).

    Returns:
        The lowercase six-digit hex string when ``value`` is a valid
        ``#rrggbb`` colour (case-insensitive input), else ``None``.

    Raises:
        Nothing — invalid values are reported as ``None``.
    """
    if not isinstance(value, str):
        return None
    try:
        rgb = color.hex_to_rgb(value)
    except ValueError:
        return None
    return color.rgb_to_hex(rgb)


def _is_v1_doc(doc: object) -> bool:
    """Report whether a parsed JSON document has the v1 branding shape.

    A valid document is an object with integer ``schema_version`` 1
    (booleans rejected) and a ``teams`` object.

    Args:
        doc: The parsed JSON value to inspect.

    Returns:
        ``True`` when ``doc`` is a dict with ``schema_version == 1``
        and a dict ``teams`` member, else ``False``.

    Raises:
        Nothing.
    """
    if not isinstance(doc, dict):
        return False
    version = doc.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        return False
    if version != 1:
        return False
    return isinstance(doc.get("teams"), dict)


def load_branding_doc(path) -> dict:
    """Load the P39a team-branding artifact, fail-soft (D5).

    Reads and parses ``path`` as JSON, requiring the v1 shape (an
    object with ``schema_version == 1`` and a ``teams`` object). Any
    problem is logged and yields ``{}``: a missing file logs one
    WARNING saying teams ship tag/logo null and neutral colours; an
    unreadable file, invalid JSON or unexpected shape logs one WARNING
    and also yields ``{}``. The returned mapping is the raw ``teams``
    object; per-field validation happens in :func:`build_identities`.

    Args:
        path: The branding artifact path (path-like).

    Returns:
        The ``teams`` mapping (``dict``), or ``{}`` when the file is
        missing or malformed. Never raises for data problems.

    Raises:
        Nothing — all read/parse/shape problems are logged and
        swallowed.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.warning(
            "team branding file %s not found; teams ship tag/logo "
            "null and neutral colours",
            path,
        )
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(
            "team branding file %s is unreadable (%s); teams ship "
            "tag/logo null and neutral colours",
            path,
            exc,
        )
        return {}
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.warning(
            "team branding file %s is not valid JSON (%s); teams "
            "ship tag/logo null and neutral colours",
            path,
            exc,
        )
        return {}
    if not _is_v1_doc(doc):
        logger.warning(
            "team branding file %s has an unexpected shape; teams "
            "ship tag/logo null and neutral colours",
            path,
        )
        return {}
    return doc["teams"]


def _validate_override_entry(
    team_id: object, entry: object
) -> tuple[dict | None, str | None]:
    """Validate one override entry and return a normalised copy.

    Enforces D3: the team id is a non-empty string without whitespace;
    the entry is an object with only the keys ``name``, ``reason``,
    ``primary``, ``secondary`` and ``tag``; ``reason`` is a required
    non-empty string; ``name`` (when present) is a string;
    ``primary``/``secondary`` (when present) are valid ``#rrggbb``
    strings or ``null`` (re-emitted lowercase); ``tag`` (when present)
    is a non-empty string (never ``null``). Only keys present in the
    input appear in the normalised copy.

    Args:
        team_id: The mapping key naming the team (normally a string).
        entry: The candidate override entry value.

    Returns:
        A ``(normalised, None)`` tuple on success, or a
        ``(None, reason)`` tuple naming the first validation failure.

    Raises:
        Nothing — every failure is returned as an error string.
    """
    if (
        not isinstance(team_id, str)
        or team_id == ""
        or any(ch.isspace() for ch in team_id)
    ):
        return None, "team id must be non-empty without whitespace"
    if not isinstance(entry, dict):
        return None, "entry must be an object"
    unknown = sorted(set(entry) - _ALLOWED_OVERRIDE_KEYS)
    if unknown:
        return None, f"unknown field(s): {', '.join(unknown)}"
    reason = entry.get("reason")
    if not isinstance(reason, str) or reason.strip() == "":
        return None, "reason must be a non-empty string"
    if "name" in entry and not isinstance(entry["name"], str):
        return None, "name must be a string"
    normalised: dict = {"reason": reason}
    if "name" in entry:
        normalised["name"] = entry["name"]
    for key in ("primary", "secondary"):
        if key not in entry:
            continue
        value = entry[key]
        if value is None:
            normalised[key] = None
            continue
        if not isinstance(value, str):
            return None, f"{key} must be a #rrggbb hex string or null"
        try:
            rgb = color.hex_to_rgb(value)
        except ValueError:
            return None, f"{key} must be a #rrggbb hex string or null"
        normalised[key] = color.rgb_to_hex(rgb)
    if "tag" in entry:
        tag = entry["tag"]
        if not isinstance(tag, str) or tag == "":
            return None, "tag must be a non-empty string"
        normalised["tag"] = tag
    return normalised, None


def load_overrides_doc(path) -> dict:
    """Load and validate ``team_branding_overrides.json``, fail-soft (D3).

    A missing file logs one INFO and yields ``{}``. An unreadable file,
    invalid JSON, wrong top-level shape or ``schema_version != 1`` logs
    one WARNING and yields ``{}``. Each entry in ``teams`` is validated
    via :func:`_validate_override_entry`: an invalid entry logs one
    WARNING naming the team id and the reason, is ignored, and the
    remaining valid entries still apply.

    Args:
        path: The overrides file path (path-like).

    Returns:
        A mapping ``team_id -> normalised override entry`` containing
        only valid entries; ``{}`` on a file-level problem. Never
        raises for data problems.

    Raises:
        Nothing — all read/parse/shape/entry problems are logged and
        handled.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.info(
            "team branding overrides file %s not found; no overrides "
            "applied",
            path,
        )
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(
            "team branding overrides file %s is unreadable (%s); no "
            "overrides applied",
            path,
            exc,
        )
        return {}
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.warning(
            "team branding overrides file %s is not valid JSON (%s); "
            "no overrides applied",
            path,
            exc,
        )
        return {}
    if not _is_v1_doc(doc):
        logger.warning(
            "team branding overrides file %s has an unexpected shape "
            "or schema_version; no overrides applied",
            path,
        )
        return {}
    validated: dict = {}
    for team_id, entry in doc["teams"].items():
        normalised, error = _validate_override_entry(team_id, entry)
        if normalised is None:
            logger.warning(
                "team branding overrides file %s: ignoring team %r: %s",
                path,
                team_id,
                error,
            )
            continue
        validated[team_id] = normalised
    return validated


def _resolve_logo(
    team_id: str, entry: Mapping[str, object], logo_root
) -> str | None:
    """Resolve one team's self-hosted logo path (D5).

    Returns ``"/logos/<team_id>.png"`` only when every condition holds:
    ``team_id`` is digit-only, the branding entry has ``status ==
    "ok"``, its ``logo_path`` equals ``"logos/<team_id>.png"``, a
    ``logo_root`` was supplied, and that file exists under it.
    Otherwise returns ``None``.

    Args:
        team_id: The stable team id string.
        entry: The team's raw branding entry mapping (possibly empty or
            malformed).
        logo_root: The directory holding ``logos/`` (the site's public
            root), or ``None`` to forbid logos.

    Returns:
        The site path ``"/logos/<team_id>.png"`` or ``None``.

    Raises:
        Nothing — filesystem errors are treated as a missing file.
    """
    if logo_root is None:
        return None
    if _DIGIT_TEAM_ID_RE.match(team_id) is None:
        return None
    if entry.get("status") != "ok":
        return None
    expected = f"logos/{team_id}.png"
    if entry.get("logo_path") != expected:
        return None
    try:
        if (Path(logo_root) / expected).is_file():
            return f"/logos/{team_id}.png"
    except OSError:
        return None
    return None


def build_identities(
    branding_doc: Mapping[str, object],
    overrides_doc: Mapping[str, object],
    *,
    logo_root,
) -> dict[str, TeamIdentity]:
    """Build per-team identities from branding data and overrides (D3/D5).

    ``branding_doc`` is the teams mapping returned by
    :func:`load_branding_doc` and ``overrides_doc`` the validated
    mapping returned by :func:`load_overrides_doc`. For every team id
    present in either mapping: the tag and raw colours are taken from
    the override when the key is present, else from the branding entry
    (validated/ignored per field); a primary of ``None`` makes the team
    colourless and ignores its secondary; the logo is resolved by
    :func:`_resolve_logo`. An override may name a team absent from the
    branding data (logo stays ``None``). Fail-soft: malformed entries
    or fields are treated as absent rather than raising.

    Args:
        branding_doc: Mapping ``team_id -> raw branding entry`` (may be
            empty, may contain non-dict entries).
        overrides_doc: Mapping ``team_id -> validated override entry``
            (may be empty).
        logo_root: The site public directory (keyword-only), or
            ``None`` so every logo is ``None``.

    Returns:
        A dict mapping each known ``team_id`` to its frozen
        :class:`TeamIdentity`, in sorted team-id order.

    Raises:
        Nothing — malformed data is treated as absent fields.
    """
    branding = (
        branding_doc if isinstance(branding_doc, Mapping) else {}
    )
    overrides = (
        overrides_doc if isinstance(overrides_doc, Mapping) else {}
    )
    identities: dict[str, TeamIdentity] = {}
    team_ids = sorted(
        {
            team_id
            for team_id in set(branding) | set(overrides)
            if isinstance(team_id, str) and team_id != ""
        }
    )
    for team_id in team_ids:
        raw_entry = branding.get(team_id)
        entry = raw_entry if isinstance(raw_entry, Mapping) else {}
        raw_override = overrides.get(team_id)
        override = (
            raw_override if isinstance(raw_override, Mapping) else {}
        )
        entry_tag = entry.get("tag")
        if not isinstance(entry_tag, str) or entry_tag == "":
            entry_tag = None
        override_tag = override.get("tag")
        if isinstance(override_tag, str) and override_tag != "":
            tag = override_tag
        else:
            tag = entry_tag
        if "primary" in override:
            primary = _normalise_hex(override.get("primary"))
        else:
            primary = _normalise_hex(entry.get("primary"))
        if primary is None:
            secondary = None
        elif "secondary" in override:
            secondary = _normalise_hex(override.get("secondary"))
        else:
            secondary = _normalise_hex(entry.get("secondary"))
        identities[team_id] = TeamIdentity(
            tag=tag,
            logo=_resolve_logo(team_id, entry, logo_root),
            primary=primary,
            secondary=secondary,
        )
    return identities


def theme_pair(hex_: str) -> tuple[str, str]:
    """Clamp one colour into its light and dark theme variants (D6).

    Parses ``hex_`` and clamps its relative luminance into
    ``[0.0, LIGHT_MAX_LUMINANCE]`` for the light variant and
    ``[DARK_MIN_LUMINANCE, 1.0]`` for the dark variant, preserving HLS
    hue/saturation. A colour already inside a bound is returned
    unchanged for that theme.

    Args:
        hex_: A ``#rrggbb`` colour string (case-insensitive).

    Returns:
        A ``(light_hex, dark_hex)`` tuple of lowercase ``#rrggbb``
        strings.

    Raises:
        ValueError: If ``hex_`` is not a valid ``#rrggbb`` colour
            (propagated from :func:`utils.color.hex_to_rgb`).
    """
    rgb = color.hex_to_rgb(hex_)
    light = color.clamp_luminance(rgb, 0.0, LIGHT_MAX_LUMINANCE)
    dark = color.clamp_luminance(rgb, DARK_MIN_LUMINANCE, 1.0)
    return color.rgb_to_hex(light), color.rgb_to_hex(dark)


def _identity_palettes(
    identity: TeamIdentity,
) -> tuple[contract.TeamColor, contract.TeamColor | None]:
    """Build a team's primary and secondary theme colour pairs (D7).

    A colourless identity (``primary is None``) has the neutral base
    pair as its primary and no secondary; otherwise both raw colours
    are clamped per theme via :func:`theme_pair`.

    Args:
        identity: The team identity to convert.

    Returns:
        A ``(primary_pair, secondary_pair)`` tuple where
        ``primary_pair`` is always a ``TeamColor`` dict and
        ``secondary_pair`` is ``None`` when absent/ignored.

    Raises:
        ValueError: If an identity carries an invalid hex colour
            (propagated from :func:`theme_pair`).
    """
    if identity.primary is None:
        neutral: contract.TeamColor = {
            "light": NEUTRAL_BASE,
            "dark": NEUTRAL_BASE,
        }
        return neutral, None
    light, dark = theme_pair(identity.primary)
    primary: contract.TeamColor = {"light": light, "dark": dark}
    secondary: contract.TeamColor | None = None
    if identity.secondary is not None:
        s_light, s_dark = theme_pair(identity.secondary)
        secondary = {"light": s_light, "dark": s_dark}
    return primary, secondary


def palette_delta(x: contract.TeamColor, y: contract.TeamColor) -> float:
    """Return the worst-theme CIE76 distance between two palettes (D7).

    Computes ``min(ΔE76(lab(x.light), lab(y.light)),
    ΔE76(lab(x.dark), lab(y.dark)))`` so the theme with the smaller
    separation decides whether two teams clash.

    Args:
        x: The first ``TeamColor`` pair (``light``/``dark`` hexes).
        y: The second ``TeamColor`` pair.

    Returns:
        The non-negative minimum theme distance.

    Raises:
        KeyError: If either pair lacks ``light`` or ``dark``.
        ValueError: If any hex string is invalid (propagated from
            :func:`utils.color.hex_to_rgb`).
    """
    light = color.delta_e76(
        color.rgb_to_lab(color.hex_to_rgb(x["light"])),
        color.rgb_to_lab(color.hex_to_rgb(y["light"])),
    )
    dark = color.delta_e76(
        color.rgb_to_lab(color.hex_to_rgb(x["dark"])),
        color.rgb_to_lab(color.hex_to_rgb(y["dark"])),
    )
    return min(light, dark)


def _is_clash(
    x: contract.TeamColor, y: contract.TeamColor
) -> bool:
    """Report whether two palettes clash under the current threshold.

    A clash is ``palette_delta(x, y) < CLASH_DELTA_E`` (strict). Reads
    the module-level :data:`CLASH_DELTA_E` at call time so tests can
    monkeypatch it.

    Args:
        x: The first palette pair.
        y: The second palette pair.

    Returns:
        ``True`` when the pair clashes, else ``False``.

    Raises:
        KeyError / ValueError: Propagated from :func:`palette_delta`
            for a malformed palette or hex.
    """
    return palette_delta(x, y) < CLASH_DELTA_E


def _lab_lightness(hex_: str) -> float:
    """Return the CIELAB L* lightness of one hex colour.

    Args:
        hex_: A ``#rrggbb`` colour string.

    Returns:
        The ``L*`` component from :func:`utils.color.rgb_to_lab`.

    Raises:
        ValueError: If ``hex_`` is not a valid ``#rrggbb`` colour
            (propagated from :func:`utils.color.hex_to_rgb`).
    """
    return color.rgb_to_lab(color.hex_to_rgb(hex_))[0]


def _neutral_alternative(palette: contract.TeamColor) -> contract.TeamColor:
    """Choose the rule-4 neutral alternative per theme (D7).

    For each theme, picks whichever of :data:`NEUTRAL_BASE` or
    :data:`NEUTRAL_ALT` for that theme has the larger absolute CIELAB
    ``L*`` difference from ``palette[theme]``; ties choose
    :data:`NEUTRAL_BASE`.

    Args:
        palette: The A-side primary palette being contrasted.

    Returns:
        A ``TeamColor`` dict of the chosen neutral per theme.

    Raises:
        KeyError: If ``palette`` lacks ``light`` or ``dark``.
        ValueError: If a hex is invalid (propagated from
            :func:`_lab_lightness`).
    """
    base_l = _lab_lightness(NEUTRAL_BASE)
    chosen: dict[str, str] = {}
    for theme in ("light", "dark"):
        target_l = _lab_lightness(palette[theme])
        base_delta = abs(base_l - target_l)
        alt_hex = NEUTRAL_ALT[theme]
        alt_delta = abs(_lab_lightness(alt_hex) - target_l)
        chosen[theme] = alt_hex if alt_delta > base_delta else NEUTRAL_BASE
    return {"light": chosen["light"], "dark": chosen["dark"]}


def resolve_pair_with_rule(
    identity_a: TeamIdentity, identity_b: TeamIdentity
) -> tuple[contract.TeamColor, contract.TeamColor, int]:
    """Resolve one oriented team pair and report which D7 rule fired.

    Implements the D7 rules in order (1 no clash; 2 B's secondary
    against A's primary; 3 A's secondary against B's primary; 4 A's
    primary against a per-theme neutral alternative). The orientation
    is the record's ``team_a`` / ``team_b``.

    Args:
        identity_a: The A-side team identity.
        identity_b: The B-side team identity.

    Returns:
        A ``(color_a, color_b, rule)`` tuple where the colours are
        ``TeamColor`` dicts and ``rule`` is the 1-based rule number
        (1-4) that produced them.

    Raises:
        ValueError: If an identity carries an invalid hex colour
            (propagated from :func:`theme_pair`).
    """
    p_a, s_a = _identity_palettes(identity_a)
    p_b, s_b = _identity_palettes(identity_b)
    if not _is_clash(p_a, p_b):
        return p_a, p_b, 1
    if s_b is not None and not _is_clash(p_a, s_b):
        return p_a, s_b, 2
    if s_a is not None and not _is_clash(s_a, p_b):
        return s_a, p_b, 3
    return p_a, _neutral_alternative(p_a), 4


def resolve_pair(
    identity_a: TeamIdentity, identity_b: TeamIdentity
) -> tuple[contract.TeamColor, contract.TeamColor]:
    """Resolve one oriented team pair to its two ``TeamColor`` pairs.

    Calls :func:`resolve_pair_with_rule` and returns only the two
    resolved colours (rule 1-4 per D7).

    Args:
        identity_a: The A-side team identity.
        identity_b: The B-side team identity.

    Returns:
        A ``(color_a, color_b)`` tuple of ``TeamColor`` dicts.

    Raises:
        ValueError: If an identity carries an invalid hex colour
            (propagated from :func:`theme_pair`).
    """
    color_a, color_b, _rule = resolve_pair_with_rule(
        identity_a, identity_b
    )
    return color_a, color_b


def _brand_records(
    records: Sequence[dict],
    identities: Mapping[str, TeamIdentity],
) -> tuple[list[dict], set[str], int]:
    """Apply resolved identity to one record sequence without mutation.

    Returns new record dicts (the input records and their team dicts
    are not mutated) whose ``team_a`` / ``team_b`` are the original
    team dicts extended with ``tag``, ``logo`` and ``color``. A team id
    missing from ``identities`` uses the all-None colourless identity.

    Args:
        records: The fixture or result records to brand.
        identities: The ``team_id -> TeamIdentity`` mapping.

    Returns:
        A ``(new_records, seen_team_ids, clashes)`` tuple where
        ``clashes`` counts records resolved by rule 2, 3 or 4.

    Raises:
        KeyError: If a record lacks ``team_a``/``team_b`` or a team
            lacks ``id`` (propagated unchanged).
    """
    new_records: list[dict] = []
    seen: set[str] = set()
    clashes = 0
    for record in records:
        team_a_in = record["team_a"]
        team_b_in = record["team_b"]
        id_a = identities.get(team_a_in["id"], _EMPTY_IDENTITY)
        id_b = identities.get(team_b_in["id"], _EMPTY_IDENTITY)
        seen.add(team_a_in["id"])
        seen.add(team_b_in["id"])
        color_a, color_b, rule = resolve_pair_with_rule(id_a, id_b)
        if rule != 1:
            clashes += 1
        new_record = dict(record)
        new_record["team_a"] = {
            **team_a_in,
            "tag": id_a.tag,
            "logo": id_a.logo,
            "color": color_a,
        }
        new_record["team_b"] = {
            **team_b_in,
            "tag": id_b.tag,
            "logo": id_b.logo,
            "color": color_b,
        }
        new_records.append(new_record)
    return new_records, seen, clashes


def apply_identities(
    fixtures: Sequence[dict],
    results: Sequence[dict],
    identities: Mapping[str, TeamIdentity],
) -> tuple[list[dict], list[dict], dict]:
    """Brand every fixture and result record with resolved identities.

    Runs the D7 pass over ``fixtures`` then ``results``, returning new
    record dicts with ``team_a``/``team_b`` carrying ``tag``, ``logo``
    and ``color`` (inputs are not mutated; a second call over the
    output is idempotent). A team absent from ``identities`` gets null
    tag/logo and the neutral colour.

    Args:
        fixtures: The upcoming fixture records.
        results: The completed-match result records.
        identities: The ``team_id -> TeamIdentity`` mapping from
            :func:`build_identities`.

    Returns:
        A ``(new_fixtures, new_results, stats)`` tuple where
        ``stats`` is ``{"teams": n_distinct, "branded":
        n_with_brand_colour, "neutral": n_colourless, "clashes":
        n_records_resolved_by_rule_2_3_4}`` over the distinct team ids
        encountered.

    Raises:
        KeyError: If a record lacks ``team_a``/``team_b`` or a team
            lacks ``id`` (propagated from :func:`_brand_records`).
        ValueError: If an identity carries an invalid hex colour
            (propagated from :func:`theme_pair`).
    """
    new_fixtures, seen_f, clashes_f = _brand_records(fixtures, identities)
    new_results, seen_r, clashes_r = _brand_records(results, identities)
    seen = seen_f | seen_r
    branded = sum(
        1
        for team_id in seen
        if identities.get(team_id, _EMPTY_IDENTITY).primary is not None
    )
    stats = {
        "teams": len(seen),
        "branded": branded,
        "neutral": len(seen) - branded,
        "clashes": clashes_f + clashes_r,
    }
    return new_fixtures, new_results, stats
