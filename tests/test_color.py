"""Unit tests for the pure colour primitives in ``utils/color.py``."""

import colorsys
import math

import pytest

from utils import color


def test_hex_rgb_round_trip_and_case_insensitivity():
    # Hex parsing and formatting round-trip, and hex input is case
    # insensitive.
    assert color.hex_to_rgb("#ff5900") == (255, 89, 0)
    assert color.hex_to_rgb("#FFDE00") == (255, 222, 0)
    assert color.rgb_to_hex((255, 89, 0)) == "#ff5900"
    assert color.rgb_to_hex(color.hex_to_rgb("#AbCdEf")) == "#abcdef"


@pytest.mark.parametrize(
    "bad_hex", ["ff0000", "#fff", "#gggggg", "", "#1234567"]
)
def test_hex_to_rgb_rejects_invalid_strings(bad_hex):
    # Malformed hex colours raise ValueError.
    with pytest.raises(ValueError):
        color.hex_to_rgb(bad_hex)


@pytest.mark.parametrize(
    "bad_rgb", [(256, 0, 0), (-1, 0, 0), (0, 0, 300), (1, 2), (1, 2, 3, 4)]
)
def test_rgb_to_hex_rejects_out_of_range_or_bad_length(bad_rgb):
    # Out-of-range channels and wrong-length tuples raise ValueError.
    with pytest.raises(ValueError):
        color.rgb_to_hex(bad_rgb)


def test_relative_luminance_white_and_black():
    # WCAG relative luminance is exactly 1.0 for white and 0.0 for black.
    assert color.relative_luminance((255, 255, 255)) == pytest.approx(1.0)
    assert color.relative_luminance((0, 0, 0)) == pytest.approx(0.0)


def test_contrast_ratio_white_black_is_21_and_symmetric():
    # Black/white contrast is 21:1 and the ratio is symmetric.
    white = (255, 255, 255)
    black = (0, 0, 0)
    assert abs(color.contrast_ratio(white, black) - 21.0) < 1e-9
    assert color.contrast_ratio(white, black) == pytest.approx(
        color.contrast_ratio(black, white)
    )


def test_rgb_to_lab_reference_values():
    # Reference CIELAB coordinates for white and pure red.
    white = color.rgb_to_lab((255, 255, 255))
    assert white[0] == pytest.approx(100.0, abs=0.01)
    assert white[1] == pytest.approx(0.0, abs=0.01)
    assert white[2] == pytest.approx(0.0, abs=0.01)
    red = color.rgb_to_lab((255, 0, 0))
    assert red[0] == pytest.approx(53.24, abs=0.05)
    assert red[1] == pytest.approx(80.09, abs=0.05)
    assert red[2] == pytest.approx(67.20, abs=0.05)


def test_delta_e76_identical_is_zero():
    # Identical CIELAB coordinates have zero distance.
    lab = color.rgb_to_lab((12, 34, 56))
    assert color.delta_e76(lab, lab) == 0.0


def test_clamp_luminance_yellow_darkens_preserving_hue():
    # Bright yellow is darkened into hi=0.28 with its HLS hue kept.
    source = color.hex_to_rgb("#ffde00")
    clamped = color.clamp_luminance(source, 0.0, 0.28)
    assert color.relative_luminance(clamped) <= 0.28
    src_hue = colorsys.rgb_to_hls(*(c / 255 for c in source))[0]
    out_hue = colorsys.rgb_to_hls(*(c / 255 for c in clamped))[0]
    diff = abs(src_hue - out_hue)
    assert min(diff, 1.0 - diff) <= 0.01


def test_clamp_luminance_dark_blue_lightens():
    # Dark navy is lightened to at least lo=0.126.
    clamped = color.clamp_luminance(color.hex_to_rgb("#0b1f4f"), 0.126, 1.0)
    assert color.relative_luminance(clamped) >= 0.126


def test_clamp_luminance_in_range_returns_unchanged():
    # An in-range colour is returned without modification.
    source = (128, 128, 128)
    assert color.clamp_luminance(source, 0.0, 1.0) == source


def test_clamp_luminance_rejects_inverted_bounds():
    # lo > hi is a programming error and raises ValueError.
    with pytest.raises(ValueError):
        color.clamp_luminance((10, 20, 30), 0.5, 0.4)
    with pytest.raises(ValueError):
        color.clamp_luminance((10, 20, 30), -0.1, 0.4)


def test_extract_all_red_primary_and_no_secondary():
    # An all-red logo yields red primary and no secondary.
    pixels = [(255, 0, 0, 255)] * 50
    result = color.extract_brand_colors(pixels)
    assert result.primary == "#ff0000"
    assert result.secondary is None
    assert result.chromatic_fraction == pytest.approx(1.0)


def test_extract_red_blue_split_with_secondary():
    # A 70/30 red/blue logo yields red primary and blue secondary.
    pixels = [(255, 0, 0, 255)] * 70 + [(0, 0, 255, 255)] * 30
    result = color.extract_brand_colors(pixels)
    assert result.primary == "#ff0000"
    assert result.secondary == "#0000ff"


def test_extract_small_secondary_below_ten_percent_is_none():
    # A 5 % blue minority is below the 10 % secondary threshold.
    pixels = [(255, 0, 0, 255)] * 95 + [(0, 0, 255, 255)] * 5
    result = color.extract_brand_colors(pixels)
    assert result.primary == "#ff0000"
    assert result.secondary is None


def test_extract_red_and_orange_too_close_for_secondary():
    # Orange (hue ~20 degrees) is within 45 degrees of red, so no
    # secondary colour is reported.
    pixels = [(255, 0, 0, 255)] * 70 + [(255, 128, 0, 255)] * 30
    result = color.extract_brand_colors(pixels)
    assert result.primary == "#ff0000"
    assert result.secondary is None


def test_extract_grays_whites_blacks_are_monochrome():
    # Achromatic pixels produce no colours.
    pixels = (
        [(128, 128, 128, 255)] * 20
        + [(255, 255, 255, 255)] * 20
        + [(0, 0, 0, 255)] * 20
    )
    result = color.extract_brand_colors(pixels)
    assert result.primary is None
    assert result.secondary is None


def test_extract_below_chromatic_pixel_threshold_is_monochrome():
    # Fewer than 20 chromatic pixels is always monochrome.
    pixels = [(128, 128, 128, 255)] * 95 + [(255, 0, 0, 255)] * 5
    result = color.extract_brand_colors(pixels)
    assert result.primary is None
    assert result.secondary is None


def test_extract_ignores_transparent_pixels():
    # A large transparent blue field must not create a secondary blue.
    pixels = [(0, 0, 255, 0)] * 100 + [(255, 0, 0, 255)] * 30
    result = color.extract_brand_colors(pixels)
    assert result.primary == "#ff0000"
    assert result.secondary is None
    assert result.chromatic_fraction == pytest.approx(1.0)


def test_extract_empty_or_all_transparent_input():
    # No opaque pixels yields two Nones and a 0.0 fraction.
    empty = color.extract_brand_colors([])
    assert empty.primary is None
    assert empty.secondary is None
    assert empty.chromatic_fraction == 0.0
    all_transparent = color.extract_brand_colors([(0, 0, 255, 0)] * 10)
    assert all_transparent.primary is None
    assert all_transparent.secondary is None
    assert all_transparent.chromatic_fraction == 0.0


def test_extract_bin_tie_chooses_lowest_index():
    # Equal-count red (bin 0) and blue (bin 16) pick the lower bin 0
    # as primary, leaving blue as the secondary.
    pixels = [(255, 0, 0, 255)] * 50 + [(0, 0, 255, 255)] * 50
    result = color.extract_brand_colors(pixels)
    assert result.primary == "#ff0000"
    assert result.secondary == "#0000ff"


def test_extract_is_deterministic_across_runs():
    # Repeated extraction over the same pixels returns equal results.
    pixels = (
        [(255, 0, 0, 255)] * 40
        + [(0, 0, 255, 255)] * 20
        + [(0, 255, 0, 255)] * 10
        + [(10, 10, 10, 255)] * 30
    )
    first = color.extract_brand_colors(pixels)
    second = color.extract_brand_colors(pixels)
    assert first == second
    assert first.chromatic_fraction == pytest.approx(70 / 100)


def test_extract_fraction_math():
    # chromatic_fraction is C / N over opaque pixels.
    pixels = [(255, 0, 0, 255)] * 30 + [(100, 100, 100, 255)] * 70
    result = color.extract_brand_colors(pixels)
    assert math.isclose(result.chromatic_fraction, 0.3)
