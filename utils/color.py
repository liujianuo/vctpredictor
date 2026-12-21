"""Pure colour-math primitives for team branding (P39a).

This is a dependency-light leaf module (stdlib only: ``colorsys``,
``math``, ``statistics``, ``dataclasses`` and ``re``). It provides the
WCAG luminance/contrast helpers, sRGB -> CIELAB conversion and Euclidean
CIE76 ``delta_e76`` distance, a hue/saturation-preserving
luminance clamp, and the heuristic brand-colour extractor.

Nothing in this module applies contrast policy: it only extracts raw,
unclamped colours from a logo and offers the geometry primitives. Choosing
per-theme lightness bounds, applying overrides and resolving per-fixture
colour clashes belong to ``presentation/`` (P39b).

Colour extraction rule (D5)
---------------------------

1. Only opaque pixels (alpha >= 128) are considered. Let ``N`` be their
   count; ``N == 0`` yields ``(None, None)``.
2. Each opaque pixel is converted to HSV. Chromatic pixels are those with
   saturation >= 0.25 and value >= 0.20 (this drops near-white,
   near-black and grays).
3. If the chromatic count ``C`` is below ``max(0.03 * N, 20)`` the logo
   is treated as monochrome and both colours are ``None``.
4. Hue is binned into 24 bins of 15 degrees. The primary bin ``b1`` is
   the largest-count bin (ties -> lowest index); the primary cluster is
   bins ``b1-1, b1, b1+1`` (circular) and the primary colour is the
   per-channel ``median_low`` of the chromatic pixels in that cluster.
5. The secondary bin ``b2`` is the largest-count bin whose circular
   distance from ``b1`` is at least 3 bins (45 degrees), ties -> lowest
   index. It is accepted only when its count is at least 10 % of ``C``;
   its cluster excludes any bin in the primary cluster and its colour is
   again the per-channel ``median_low``.
6. Colours are returned as lowercase ``#rrggbb`` and
   ``chromatic_fraction`` is ``C / N`` (0.0 when ``N == 0``).
"""

from __future__ import annotations

import colorsys
import math
import re
import statistics
from collections.abc import Iterable
from dataclasses import dataclass

_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

# D5 thresholds.
_OPAQUE_ALPHA = 128
_MIN_SATURATION = 0.25
_MIN_VALUE = 0.20
_MIN_CHROMATIC_FRACTION = 0.03
_MIN_CHROMATIC_PIXELS = 20
_HUE_BINS = 24
_SECONDARY_MIN_DISTANCE = 3
_SECONDARY_MIN_SHARE = 0.10

# WCAG 2.x sRGB linearisation constants.
_WCAG_LINEAR_THRESHOLD = 0.04045
_WCAG_LINEAR_DIVISOR = 12.92
_WCAG_GAMMA_OFFSET = 0.055
_WCAG_GAMMA_SCALE = 1.055
_WCAG_GAMMA_EXPONENT = 2.4
_LUMA_R = 0.2126
_LUMA_G = 0.7152
_LUMA_B = 0.0722

# D65 reference white for sRGB -> XYZ -> CIELAB.
_XN = 0.95047
_YN = 1.0
_ZN = 1.08883
_LAB_EPSILON = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0


@dataclass(frozen=True)
class BrandColors:
    """Extracted brand colours of one logo (raw, unclamped).

    Attributes:
        primary: The dominant chromatic colour as lowercase
            ``#rrggbb``, or ``None`` when the logo is monochrome or has
            no opaque pixels.
        secondary: A distinct second chromatic colour as lowercase
            ``#rrggbb``, or ``None`` when no secondary hue passed the
            share/distance thresholds.
        chromatic_fraction: The fraction of opaque pixels that were
            chromatic (``C / N``), or ``0.0`` when there were no
            opaque pixels.
    """

    primary: str | None
    secondary: str | None
    chromatic_fraction: float


def hex_to_rgb(s: str) -> tuple[int, int, int]:
    """Parse a ``#rrggbb`` colour string into an RGB triple.

    Args:
        s: A six-digit hexadecimal colour string prefixed with ``#``;
            hex digits are case-insensitive.

    Returns:
        An ``(r, g, b)`` tuple of ints in the range 0-255.

    Raises:
        ValueError: If ``s`` is not exactly ``#`` followed by six
            hexadecimal digits.
    """
    if not isinstance(s, str) or _HEX_RE.match(s) is None:
        raise ValueError(f"invalid hex colour: {s!r}")
    return (
        int(s[1:3], 16),
        int(s[3:5], 16),
        int(s[5:7], 16),
    )


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    """Format an RGB triple as a lowercase ``#rrggbb`` string.

    Args:
        rgb: An ``(r, g, b)`` sequence of integer channels, each in the
            range 0-255.

    Returns:
        The lowercase ``#rrggbb`` representation, e.g. ``"#ff5900"``.

    Raises:
        ValueError: If ``rgb`` does not have exactly three integer
            channels, or any channel is outside 0-255.
    """
    if len(rgb) != 3:
        raise ValueError(f"RGB tuple must have 3 channels: {rgb!r}")
    channels: list[int] = []
    for channel in rgb:
        if not 0 <= channel <= 255:
            raise ValueError(f"RGB channel out of range 0-255: {rgb!r}")
        channels.append(channel)
    r, g, b = channels
    return f"#{r:02x}{g:02x}{b:02x}"


def _srgb_channel_to_linear(channel: int) -> float:
    """Linearise one 0-255 sRGB channel per WCAG 2.x.

    Args:
        channel: An 8-bit sRGB channel value in the range 0-255.

    Returns:
        The linear-light channel value in the range 0.0-1.0.

    Raises:
        ValueError: If ``channel`` is outside 0-255.
    """
    if not 0 <= channel <= 255:
        raise ValueError(f"RGB channel out of range 0-255: {channel!r}")
    value = channel / 255.0
    if value <= _WCAG_LINEAR_THRESHOLD:
        return value / _WCAG_LINEAR_DIVISOR
    return (
        (value + _WCAG_GAMMA_OFFSET) / _WCAG_GAMMA_SCALE
    ) ** _WCAG_GAMMA_EXPONENT


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    """Return the WCAG 2.x relative luminance of an sRGB colour.

    Linearises each channel with the 0.04045 / 12.92 / 2.4 rule and
    combines them with the 0.2126 / 0.7152 / 0.0722 luminance weights.

    Args:
        rgb: An ``(r, g, b)`` triple of integer channels in 0-255.

    Returns:
        The relative luminance in the range 0.0 (black) to 1.0 (white).

    Raises:
        ValueError: If ``rgb`` does not have three integer channels in
            the range 0-255.
    """
    if len(rgb) != 3:
        raise ValueError(f"RGB tuple must have 3 channels: {rgb!r}")
    r, g, b = rgb
    return (
        _LUMA_R * _srgb_channel_to_linear(r)
        + _LUMA_G * _srgb_channel_to_linear(g)
        + _LUMA_B * _srgb_channel_to_linear(b)
    )


def contrast_ratio(
    rgb1: tuple[int, int, int], rgb2: tuple[int, int, int]
) -> float:
    """Return the WCAG 2.x contrast ratio between two sRGB colours.

    Args:
        rgb1: The first ``(r, g, b)`` colour.
        rgb2: The second ``(r, g, b)`` colour.

    Returns:
        The contrast ratio ``(L1 + 0.05) / (L2 + 0.05)`` with ``L1`` the
        higher of the two relative luminances; ranges from 1.0 to 21.0.

    Raises:
        ValueError: If either colour is not three integer channels in
            the range 0-255 (propagated from
            :func:`relative_luminance`).
    """
    l1 = relative_luminance(rgb1)
    l2 = relative_luminance(rgb2)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert an sRGB colour to CIELAB (D65 observer).

    Args:
        rgb: An ``(r, g, b)`` triple of integer channels in 0-255.

    Returns:
        An ``(L*, a*, b*)`` tuple of floats.

    Raises:
        ValueError: If ``rgb`` does not have three integer channels in
            the range 0-255 (propagated from
            :func:`_srgb_channel_to_linear`).
    """
    if len(rgb) != 3:
        raise ValueError(f"RGB tuple must have 3 channels: {rgb!r}")
    r, g, b = rgb
    rl = _srgb_channel_to_linear(r)
    gl = _srgb_channel_to_linear(g)
    bl = _srgb_channel_to_linear(b)
    x = 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl
    y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl
    z = 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl

    def _f(t: float) -> float:
        """Apply the CIELAB nonlinear transfer function.

        Args:
            t: The XYZ coordinate ratio ``X/Xn``, ``Y/Yn`` or ``Z/Zn``.

        Returns:
            The transfer-function value.

        Raises:
            Nothing.
        """
        if t > _LAB_EPSILON:
            return t ** (1.0 / 3.0)
        return (_LAB_KAPPA * t + 16.0) / 116.0

    fx = _f(x / _XN)
    fy = _f(y / _YN)
    fz = _f(z / _ZN)
    return (
        116.0 * fy - 16.0,
        500.0 * (fx - fy),
        200.0 * (fy - fz),
    )


def delta_e76(
    lab1: tuple[float, float, float], lab2: tuple[float, float, float]
) -> float:
    """Return the CIE76 colour difference (Euclidean CIELAB distance).

    Args:
        lab1: The first ``(L*, a*, b*)`` CIELAB coordinate.
        lab2: The second ``(L*, a*, b*)`` CIELAB coordinate.

    Returns:
        The non-negative Euclidean distance between the two coordinates.

    Raises:
        ValueError: If either coordinate does not have three values.
    """
    if len(lab1) != 3 or len(lab2) != 3:
        raise ValueError("CIELAB coordinates must have 3 components")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(lab1, lab2)))


def _hls_to_rgb8(
    hue: float, lightness: float, saturation: float
) -> tuple[int, int, int]:
    """Convert HLS floats to an 8-bit RGB triple.

    Args:
        hue: The HLS hue in the range 0.0-1.0.
        lightness: The HLS lightness in the range 0.0-1.0.
        saturation: The HLS saturation in the range 0.0-1.0.

    Returns:
        An ``(r, g, b)`` tuple of rounded 8-bit ints.

    Raises:
        Nothing.
    """
    r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
    return (
        max(0, min(255, round(r * 255))),
        max(0, min(255, round(g * 255))),
        max(0, min(255, round(b * 255))),
    )


def clamp_luminance(
    rgb: tuple[int, int, int], lo: float, hi: float
) -> tuple[int, int, int]:
    """Clamp an sRGB colour's luminance into ``[lo, hi]`` preserving HLS.

    If the colour's WCAG relative luminance already lies in ``[lo, hi]``
    it is returned unchanged. Otherwise its HLS hue and saturation are
    kept and HLS lightness is bisected (at least 40 iterations) to the
    nearest violated bound. If rounding to 8-bit channels leaves the
    luminance just outside the range, HLS lightness is stepped one 8-bit
    unit at a time toward the interior until it is inside.

    Args:
        rgb: The source ``(r, g, b)`` triple of ints in 0-255.
        lo: The minimum allowed relative luminance, in 0.0-1.0.
        hi: The maximum allowed relative luminance, in 0.0-1.0.

    Returns:
        An ``(r, g, b)`` tuple of ints in 0-255 whose relative luminance
        lies in ``[lo, hi]`` and whose HLS hue/saturation match ``rgb``
        as closely as 8-bit rounding allows.

    Raises:
        ValueError: If ``not 0 <= lo <= hi <= 1``; or if ``rgb`` is not
            a valid three-channel 8-bit colour (propagated from
            :func:`relative_luminance`).
    """
    if not (0.0 <= lo <= hi <= 1.0):
        raise ValueError(f"invalid luminance bounds: lo={lo!r}, hi={hi!r}")
    if len(rgb) != 3:
        raise ValueError(f"RGB tuple must have 3 channels: {rgb!r}")
    r, g, b = rgb
    luma = relative_luminance(rgb)
    if lo <= luma <= hi:
        return (r, g, b)
    hue, lightness, saturation = colorsys.rgb_to_hls(
        r / 255.0, g / 255.0, b / 255.0
    )
    below = luma < lo
    target = lo if below else hi

    if below:
        low, high = lightness, 1.0
        for _ in range(40):
            mid = (low + high) / 2.0
            candidate = _hls_to_rgb8(hue, mid, saturation)
            if relative_luminance(candidate) < target:
                low = mid
            else:
                high = mid
        chosen_l = high
    else:
        low, high = 0.0, lightness
        for _ in range(40):
            mid = (low + high) / 2.0
            candidate = _hls_to_rgb8(hue, mid, saturation)
            if relative_luminance(candidate) > target:
                high = mid
            else:
                low = mid
        chosen_l = low

    result = _hls_to_rgb8(hue, chosen_l, saturation)
    # 8-bit rounding can nudge the luminance just outside the bound;
    # step lightness one 8-bit unit at a time toward the interior.
    step = 1.0 / 255.0
    direction = 1.0 if below else -1.0
    for _ in range(256):
        result_luma = relative_luminance(result)
        if lo <= result_luma <= hi:
            return result
        chosen_l = max(0.0, min(1.0, chosen_l + direction * step))
        result = _hls_to_rgb8(hue, chosen_l, saturation)
    return result


def _circular_distance(bin_a: int, bin_b: int) -> int:
    """Return the circular distance between two 24-bin hue indexes.

    Args:
        bin_a: First hue-bin index in 0-23.
        bin_b: Second hue-bin index in 0-23.

    Returns:
        The minimum number of bin steps around the hue circle, in
        0-12.

    Raises:
        Nothing.
    """
    diff = abs(bin_a - bin_b)
    return min(diff, _HUE_BINS - diff)


def _median_low_hex(pixels: list[tuple[int, int, int]]) -> str:
    """Return the per-channel ``median_low`` of opaque chromatic pixels.

    Args:
        pixels: A non-empty list of ``(r, g, b)`` tuples.

    Returns:
        The lowercase ``#rrggbb`` colour built from the per-channel
        ``statistics.median_low`` values.

    Raises:
        StatisticsError: If ``pixels`` is empty (propagated from
            ``statistics.median_low``).
    """
    r = int(statistics.median_low(p[0] for p in pixels))
    g = int(statistics.median_low(p[1] for p in pixels))
    b = int(statistics.median_low(p[2] for p in pixels))
    return rgb_to_hex((r, g, b))


def extract_brand_colors(
    pixels: Iterable[tuple[int, int, int, int]],
) -> BrandColors:
    """Extract primary/secondary brand colours from RGBA pixels (D5).

    Implements the fixed rule documented in the module docstring: ignore
    pixels with alpha < 128, keep chromatic pixels (saturation >= 0.25,
    value >= 0.20), bin hue into 24 bins of 15 degrees, take the
    per-channel ``median_low`` of the primary cluster (``b1-1, b1,
    b1+1``) and, when a bin at least 3 bins away holds >= 10 % of the
    chromatic pixels, of that secondary cluster with the primary
    cluster's bins excluded. The raw colours are returned unclamped.

    Args:
        pixels: An iterable of ``(r, g, b, a)`` integer tuples. Each
            channel is expected in 0-255; the iterable may be empty.

    Returns:
        A frozen :class:`BrandColors` with lowercase ``#rrggbb``
        colours (or ``None`` when monochrome / no opaque pixels) and
        ``chromatic_fraction = C / N`` (0.0 when ``N == 0``).

    Raises:
        ValueError: If a pixel does not have exactly four channels, or
            a channel is outside 0-255.
    """
    opaque: list[tuple[int, int, int]] = []
    chromatic: list[tuple[int, int, int, int]] = []
    counts = [0] * _HUE_BINS
    for pixel in pixels:
        if len(pixel) != 4:
            raise ValueError(
                f"RGBA pixel must have 4 channels: {pixel!r}"
            )
        r, g, b, a = pixel
        for channel in pixel:
            if not 0 <= channel <= 255:
                raise ValueError(
                    f"pixel channel out of range 0-255: {pixel!r}"
                )
        if a < _OPAQUE_ALPHA:
            continue
        opaque.append((r, g, b))
        h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        if s < _MIN_SATURATION or v < _MIN_VALUE:
            continue
        hue_bin = int(h * _HUE_BINS) % _HUE_BINS
        counts[hue_bin] += 1
        chromatic.append((r, g, b, hue_bin))

    n_opaque = len(opaque)
    if n_opaque == 0:
        return BrandColors(None, None, 0.0)
    n_chromatic = len(chromatic)
    fraction = n_chromatic / n_opaque
    threshold = max(
        _MIN_CHROMATIC_FRACTION * n_opaque, _MIN_CHROMATIC_PIXELS
    )
    if n_chromatic < threshold:
        return BrandColors(None, None, fraction)

    def _argmax_bin(candidates: list[int]) -> int:
        """Pick the highest-count bin, ties to the lowest index.

        Args:
            candidates: The hue-bin indexes eligible for selection.

        Returns:
            The chosen bin index.

        Raises:
            ValueError: If ``candidates`` is empty.
        """
        if not candidates:
            raise ValueError("no candidate hue bins")
        return min(candidates, key=lambda idx: (-counts[idx], idx))

    b1 = _argmax_bin(list(range(_HUE_BINS)))
    primary_cluster = {
        (b1 - 1) % _HUE_BINS,
        b1,
        (b1 + 1) % _HUE_BINS,
    }
    primary_pixels = [
        (r, g, b)
        for r, g, b, hue_bin in chromatic
        if hue_bin in primary_cluster
    ]
    primary = _median_low_hex(primary_pixels)

    secondary_candidates = [
        idx
        for idx in range(_HUE_BINS)
        if _circular_distance(idx, b1) >= _SECONDARY_MIN_DISTANCE
    ]
    b2 = _argmax_bin(secondary_candidates)
    secondary: str | None = None
    if counts[b2] >= _SECONDARY_MIN_SHARE * n_chromatic:
        secondary_cluster = {
            (b2 - 1) % _HUE_BINS,
            b2,
            (b2 + 1) % _HUE_BINS,
        } - primary_cluster
        secondary_pixels = [
            (r, g, b)
            for r, g, b, hue_bin in chromatic
            if hue_bin in secondary_cluster
        ]
        if secondary_pixels:
            secondary = _median_low_hex(secondary_pixels)

    return BrandColors(primary, secondary, fraction)
