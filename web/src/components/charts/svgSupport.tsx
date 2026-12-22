/*
 * svgSupport.tsx — shared SVG-native helpers for the P10 chart primitives
 * (roadmap P10; presentation_layer.md §6 wire shapes, §7.2 display
 * requirements, §9 design brief).
 *
 * Mostly internal to the sibling components under `src/components/charts/`,
 * which import the geometry constants and helpers directly. The
 * display-formatting helpers (`pct`, `percentRangeBounds`,
 * `formatPercentRange`, `formatPercentWithRange`) are also re-exported from
 * the charts barrel so match-detail components share one rounding rule.
 * Consumers P11–P14 import the four public components and their prop types
 * from `@/components/charts`.
 *
 * ## Why an SVG-native hatch instead of reusing .vct-segment-overtime
 *
 * `tokens.css`'s `.vct-segment-overtime` primitive declares
 * `background-color: var(--vct-color-overtime)` **and**
 * `background-image: var(--vct-texture-overtime)` (a repeating CSS
 * linear-gradient hatch). `background-image` is a CSS box-model property:
 * it does not render on SVG shape elements (`<rect>`, `<path>`) even when
 * attached via `class`/`style`, so reusing the class unmodified on a chart
 * `<rect>` would silently drop the texture channel and leave overtime
 * distinguished by colour alone — exactly the single-channel failure mode
 * §9 / tokens.md forbid.
 *
 * The SVG-native equivalent shipped here is an `<OvertimeHatchPattern>`:
 * a diagonal-line `<pattern>` at the same visual angle and spacing as
 * `--vct-texture-overtime`, painting stripes in
 * `--vct-color-surface-raised` at 55% opacity — the *identical* stripe
 * formula the CSS token uses
 * (`color-mix(in srgb, var(--vct-color-surface-raised) 55%, transparent)`,
 * deliberately theme-neutral so it re-tints in dark mode and reads over
 * any underlying fill). The texture asset itself is therefore new and
 * SVG-specific; only the stripe colour/opacity semantics are shared.
 *
 * ## Colour-composition decision for the four-way bar (plan checklist #2's
 * ## open call — recorded here because REVIEW checks it)
 *
 * The four-way distribution bar encodes the Cartesian product
 * {A, B} × {regulation, overtime} on one horizontal span. Two of the
 * token pairs collide on the same bar, and one of the four documented
 * channels must be sacrificed per distinction:
 *
 *   - Chosen: **A/B → team colour channel** (`var(--vct-team-a)` /
 *     `var(--vct-team-b)` base fills, resolved from the enclosing
 *     `.vct-team-scope`'s per-record contract colours);
 *     **regulation/overtime → texture channel** (flat vs the hatch
 *     below). Result:
 *     [A-reg flat team-a | A-OT hatched team-a | B-OT hatched team-b |
 *     B-reg flat team-b] — four visually distinct states, no fifth
 *     colour. Every interior boundary is also marked by a thin separator
 *     line in the surface ink, so the A-OT/B-OT boundary stays visible
 *     even when the two team colours are similar or both neutral, and the
 *     split of overtime mass between the sides — the decision-relevant
 *     state — never collapses into one undifferentiated "OT region".
 *   - Rejected: grayscale regulation vs grayscale overtime hatch, A/B
 *     left to position alone. The two OT slices are adjacent and would
 *     share one hatch treatment, so the A-OT | B-OT boundary becomes
 *     invisible and the bar reads as three states (A-reg, OT-total,
 *     B-reg) — failing §7.2's "four distinguishable states" requirement.
 *
 * Consequence, stated explicitly: the four-way bar's chart does **not**
 * consume the `--vct-color-overtime` token — team colour owns the A/B
 * fills, and the hatch stripe colour (surface-raised) is fill-independent
 * by design. The gray overtime token and its CSS texture remain the
 * HTML-side overtime treatment for non-chart consumers
 * (`tokens.css`/`tokens.md`); tokens.md cross-references this module so
 * the CSS texture is not read as orphaned (see tokens.md "A/B" /
 * "Regulation/overtime" notes). In-segment `<text>` paints its glyphs in
 * `ON_FILL_LABEL_INK` (the text ink) with a surface-coloured halo stroke
 * (`ON_FILL_HALO`, `paint-order: stroke`), so the label-to-halo contrast
 * is the text-on-surface pair whatever the team colour underneath; no
 * text fill or stroke references a team variable.
 *
 * ## Pattern-id scoping
 *
 * `<pattern>` ids are generated per component instance with React's
 * `useId()` in the consuming component (never hard-coded): P13a's
 * ten-item list mounts ten `FourWayDistributionBar` instances on one page,
 * and a shared hard-coded id would make every instance after the first
 * silently reference the first instance's `<defs>`. `useId()` output in
 * React 19 (`_r_0_` / `_R_0_` style) is already CSS-safe for `url(#...)`
 * references, so no sanitisation is needed; the consuming component
 * prefixes it (e.g. `vct-ot-${useId()}`).
 *
 * ## Dimension constants ↔ token mapping
 *
 * Numeric geometry lives in the SVG viewBox's user units (these components
 * never measure DOM pixels — no ResizeObserver, server-renderable, §9 /
 * plan item 5). Constants whose values mirror `--vct-space-*` tokens
 * (4px base scale) state that mapping inline; the match is a deliberate
 * visual congruence, not a runtime read of the CSS (custom properties are
 * not readable at module scope without a DOM).
 */

import type { ReactElement } from "react";

/** Bar thickness along the bar's minor axis (mirrors --vct-space-3: 12px). */
export const BAR_THICKNESS = 12;

/** Full cap height of an interval whisker (mirrors --vct-space-1: 4px). */
export const WHISKER_CAP_LENGTH = 4;

/** SVG label font size in viewBox units (sized to fit thin segments). */
export const CHART_FONT_SIZE = 8;

/** Pattern tile side for the overtime hatch (mirrors the 8px CSS period). */
export const HATCH_TILE_SIZE = 8;

/**
 * Hatch stripe stroke width (perpendicular). The CSS texture's 2px-axial
 * stripe projects to 2/√2 ≈ 1.41px perpendicular to the line; 1.4 is the
 * SVG equivalent.
 */
export const HATCH_STROKE_WIDTH = 1.4;

/**
 * Hatch stripe opacity — the numeric form of the CSS texture's
 * `color-mix(..., 55%, transparent)` stripe blend.
 */
export const HATCH_STRIPE_OPACITY = 0.55;

/** CSS variable reference the hatch stripes are painted with. */
export const HATCH_STRIPE_COLOR = "var(--vct-color-surface-raised)";

/** Four-way bar viewBox width in user units. */
export const FOUR_WAY_VIEWBOX_WIDTH = 320;

/** Four-way bar viewBox height in user units (bar + below-bar whiskers). */
export const FOUR_WAY_VIEWBOX_HEIGHT = 26;

/** Vertical centre line of a below-bar interval whisker in user units. */
export const WHISKER_Y = 22;

/**
 * A segment is wide enough for a visible in-segment label when its width in
 * user units is at least this value (labels are additionally always exposed
 * via <title>/aria, so this only gates the decorative visible text).
 */
export const MIN_VISIBLE_SEGMENT_LABEL_WIDTH = 24;

/** Horizontal slot (bar pitch) of the scoreline bar chart, user units. */
export const SCORELINE_SLOT_WIDTH = 36;

/** Width of each scoreline bar, user units. */
export const SCORELINE_BAR_WIDTH = 22;

/**
 * Vertical space above the tallest scoreline bar reserved for the printed
 * value labels, user units (baseline − max bar height = 60 − 48 = 12).
 */
export const SCORELINE_VALUE_LABEL_SPACE = 12;

/** Maximum height of a scoreline bar at the top of the axis, user units. */
export const SCORELINE_MAX_BAR_HEIGHT = 48;

/** Y of the probability=0 baseline (bar bottoms), user units. */
export const SCORELINE_BASELINE_Y = 60;

/** Y of the scoreline tick-label text baseline, user units. */
export const SCORELINE_LABEL_Y = 70;

/** Scoreline bar chart viewBox height, user units. */
export const SCORELINE_VIEWBOX_HEIGHT = 74;

/**
 * Maximum rendered pixels per viewBox unit for the scoreline chart (caps
 * the chart's on-screen size while remaining scalable on narrow screens).
 */
export const SCORELINE_MAX_RENDER_SCALE = 2;

/** Stroke width of the whisker/band overlay glyphs, user units. */
export const OVERLAY_STROKE_WIDTH = 1.5;

/** Fill opacity of the translucent BandExtent region (soft, not a hard bar). */
export const BAND_FILL_OPACITY = 0.15;

/** CSS variable reference for the neutral overlay ink (whiskers, bands). */
export const OVERLAY_INK = "var(--vct-color-text)";

/**
 * CSS variable reference for the glyph ink of visible text drawn inside
 * coloured segments (the four-way bar labels). It is the ordinary text
 * ink, so the label sits at the text-on-surface contrast ratio (>= 4.5:1)
 * against the halo it is outlined with.
 */
export const ON_FILL_LABEL_INK = OVERLAY_INK;

/**
 * CSS variable reference for the halo stroke painted behind in-segment
 * text (the surface ink). The halo separates the label from the team
 * colour underneath it; the contrast test checks that this halo clears
 * 3:1 against every shipped team colour in both themes (and against the
 * neutral fallback) — the non-text boundary bar.
 */
export const ON_FILL_HALO = "var(--vct-color-surface)";

/**
 * Stroke width of the in-segment label halo, in viewBox units. Wide enough
 * to separate an 8-unit glyph from a saturated team fill, narrow enough
 * that the glyph counters stay open.
 */
export const ON_FILL_HALO_WIDTH = 1.75;

/**
 * Clamps a pair of axis values into [0, total] and expresses them as a
 * start offset plus a width, so callers can turn a probability-domain
 * extent into safe SVG geometry without partial-overlap bookkeeping.
 *
 * @param low - The lower endpoint (may be below 0).
 * @param high - The upper endpoint (may be above `total`; if `low` is
 *   greater than `high` the pair is swapped first, so the result always
 *   has a non-negative width).
 * @param total - The axis length to clamp into (e.g. a viewBox width).
 * @returns `{ start, width }` with `start` clamped into [0, total] and
 *   `width` the clamped span, guaranteed within [0, total].
 * @throws Nothing.
 */
export function toExtent(
  low: number,
  high: number,
  total: number,
): { start: number; width: number } {
  const lo = Math.min(low, high);
  const hi = Math.max(low, high);
  const start = Math.min(Math.max(lo, 0), total);
  const end = Math.min(Math.max(hi, 0), total);
  return { start, width: Math.max(0, end - start) };
}

/**
 * Rounds a viewBox geometry value to three decimal places of user units,
 * so computed attributes (x/y/width/height from probability arithmetic)
 * serialize as tidy numbers instead of long float tails, and DOM tests can
 * assert stable values.
 *
 * @param value - The unrounded geometry value.
 * @returns `value` rounded to the nearest 0.001.
 * @throws Nothing.
 */
export function roundSvg(value: number): number {
  return Math.round(value * 1000) / 1000;
}

/**
 * Formats a probability as a fixed two-decimal string for overlay <title>
 * fallbacks (the §9 "±0.15 written beside a number is the fallback"
 * register), e.g. 0.375 → "0.38".
 *
 * @param probability - A value in [0, 1] to format.
 * @returns The two-decimal string form (JS `toFixed` semantics: ties round
 *   away from zero, so 0.125 → "0.13").
 * @throws Nothing.
 */
export function fmt2(probability: number): string {
  return probability.toFixed(2);
}

/**
 * Formats a probability as a whole-number percentage string for labels and
 * titles, e.g. 0.125 → "13%".
 *
 * @param probability - A value in [0, 1] to format.
 * @returns `${Math.round(probability * 100)}%`.
 * @throws Nothing.
 */
export function pct(probability: number): string {
  return `${Math.round(probability * 100)}%`;
}

/**
 * Rounds a probability interval outward to whole percentage points and
 * normalises the input order, returning inclusive integer bounds `[lo, hi]`.
 *
 * The lower bound is floored and the upper bound is ceiled so the rounded
 * range never looks narrower than the raw interval; the tiny `1e-9` guard
 * keeps exact decimal values (for example 0.07 × 100 = 7.000000000000001)
 * from stepping an extra point outward. When `low > high` the pair is
 * swapped first, matching `IntervalWhiskers`'s normalisation.
 *
 * @param low - One interval endpoint as a probability (0..1).
 * @param high - The other interval endpoint as a probability (0..1).
 * @returns A tuple `[lo, hi]` of whole percentage points with `lo <= hi`.
 * @throws Nothing (pure arithmetic over the given values).
 */
export function percentRangeBounds(
  low: number,
  high: number,
): [number, number] {
  const min = Math.min(low, high);
  const max = Math.max(low, high);
  return [
    Math.floor(min * 100 + 1e-9),
    Math.ceil(max * 100 - 1e-9),
  ];
}

/**
 * Formats a probability interval as a whole-percent range string with an EN
 * DASH (U+2013) between the bounds and one `%` after the upper bound, for
 * example 0.38..0.44 → "38–44%". Bounds are rounded outward via
 * `percentRangeBounds`.
 *
 * @param low - One interval endpoint as a probability (0..1).
 * @param high - The other interval endpoint as a probability (0..1).
 * @returns `"«lo»–«hi»%"` with outward-rounded whole percents.
 * @throws Nothing (pure arithmetic and string formatting).
 */
export function formatPercentRange(low: number, high: number): string {
  const [lo, hi] = percentRangeBounds(low, high);
  return `${lo}–${hi}%`;
}

/**
 * Formats a probability together with an optional interval as the visible
 * per-map outcome text, for example "41% (38–44%)". The point uses the
 * existing `pct` rounding rule; the interval is rendered only when both
 * bounds are non-null, otherwise the point alone is returned.
 *
 * @param p - The point probability (0..1) to format.
 * @param low - The lower interval endpoint (0..1), or null when no interval
 *   was computed.
 * @param high - The upper interval endpoint (0..1), or null when no interval
 *   was computed.
 * @returns `"«point»% («lo»–«hi»%)"` when both bounds are non-null, otherwise
 *   just `"«point»%"`.
 * @throws Nothing (pure arithmetic and string formatting).
 */
export function formatPercentWithRange(
  p: number,
  low: number | null,
  high: number | null,
): string {
  if (low === null || high === null) {
    return pct(p);
  }
  return `${pct(p)} (${formatPercentRange(low, high)})`;
}

/**
 * Decides whether a visible text label fits inside a segment of the given
 * width, using a rough average-glyph-width estimate (0.62 × font size) plus
 * a small margin — deliberately deterministic, so server rendering and DOM
 * tests agree without measuring painted text (no canvas/DOM measurement).
 *
 * @param label - The label string to fit (short team label or "OT").
 * @param availableWidth - The segment width in viewBox units.
 * @param fontSize - Font size in viewBox units (defaults to CHART_FONT_SIZE).
 * @returns True when the estimated text width plus margin fits; false when
 *   the label would overflow (the label is then still exposed via <title>).
 * @throws Nothing.
 */
export function textFits(
  label: string,
  availableWidth: number,
  fontSize: number = CHART_FONT_SIZE,
): boolean {
  const estimatedTextWidth = label.length * fontSize * 0.62;
  return estimatedTextWidth + 6 <= availableWidth;
}

/**
 * SVG-native overtime-hatch <pattern> definition (see the top-of-file
 * decision block). Paints diagonal stripes rising to the right at 45° —
 * the same visual angle/spacing as the CSS `135deg` repeating gradient in
 * `--vct-texture-overtime` — in `--vct-color-surface-raised` at
 * HATCH_STRIPE_OPACITY over a transparent background, so the hatch reads
 * over whatever base fill the consuming rect carries beneath it.
 *
 * The pattern paints stripes ONLY (no fill): the OT segments of the
 * four-way bar layer a base team-colour rect underneath this pattern rect,
 * because a single shared pattern cannot know each segment's base colour.
 *
 * @param props.id - Per-component-instance pattern id (prefix of a React
 *   `useId()` value — never a hard-coded string; see the top-of-file
 *   scoping note). The consuming rect must reference it via
 *   `fill="url(#<id>)"`.
 * @returns A `<pattern>` element sized HATCH_TILE_SIZE² in user-space
 *   units containing one 45° diagonal line.
 * @throws Nothing.
 */
export function OvertimeHatchPattern({
  id,
}: {
  /** Per-component-instance pattern id (useId()-scoped by the consumer). */
  id: string;
}): ReactElement {
  return (
    <pattern
      id={id}
      patternUnits="userSpaceOnUse"
      width={HATCH_TILE_SIZE}
      height={HATCH_TILE_SIZE}
    >
      <line
        x1={0}
        y1={HATCH_TILE_SIZE}
        x2={HATCH_TILE_SIZE}
        y2={0}
        style={{ stroke: HATCH_STRIPE_COLOR }}
        strokeOpacity={HATCH_STRIPE_OPACITY}
        strokeWidth={HATCH_STROKE_WIDTH}
      />
    </pattern>
  );
}
