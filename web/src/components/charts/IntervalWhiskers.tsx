/*
 * IntervalWhiskers.tsx — the epistemic-uncertainty overlay sub-primitive
 * (roadmap P10; presentation_layer.md §7.2's second uncertainty component,
 * §9 "uncertainty is extent not text").
 *
 * Renders the classic statistical error-bar glyph — a horizontal line
 * spanning the interval with perpendicular end caps ("I-beam") — the
 * standard epistemic-CI convention. Consumed internally by
 * `FourWayDistributionBar` (one whisker per outcome segment, drawn beneath
 * the bar), and exported standalone: a bare probability + interval pair
 * may recur elsewhere before P16 closes the screen set.
 *
 * ## Distinctness from BandExtent (plan item 4 / §7.2)
 *
 * BandExtent (structural veto spread) is a soft translucent REGION with no
 * cap lines; IntervalWhiskers (epistemic uncertainty) is a hard LINE with
 * cap lines and no filled region. The two uncertainty treatments must stay
 * visually distinct — P4's correctness constraint is that structural swing
 * is never merged with epistemic width, and this component must not blur
 * that distinction back in. Colour may be shared neutral ink (not an A/B
 * or regulation/OT encoding); shape carries the distinction. A test pins
 * the structural difference.
 *
 * ## Null contract
 *
 * Nullable means "not computed", never zero (the wire schema's own rule):
 * when `intervalLow` or `intervalHigh` is null this component renders
 * nothing rather than a zero-width whisker, and the parent is expected to
 * suppress the whole overlay when the interval vectors are null. The
 * null-rendering path has a dedicated test.
 *
 * ## Test selector (P16)
 *
 * The root `<g>` carries the stable `data-interval-whiskers` attribute so
 * the P16 every-screen artifact-state test can count whiskers with a plain
 * attribute selector instead of matching on the SVG `<title>` text (which
 * is locale/content-fragile). The attribute is present exactly when the
 * component renders a glyph, i.e. exactly when the interval is non-null.
 *
 * ## Geometry contract
 *
 * The glyph is decoupled from any one parent bar's coordinate system: the
 * consumer supplies the whisker's vertical centre line (`y`), the axis
 * position of the slice centre (`centreX`), and the axis scale
 * (`unitsPerProbability`). The line spans
 * `[intervalLow, intervalHigh]` mapped into axis units and centred on
 * `centreX`, i.e. it runs from
 * `centreX − (high−low)·unitsPerProbability/2` to
 * `centreX + (high−low)·unitsPerProbability/2` — the interval endpoints
 * are the whisker's endpoints under that centred affine mapping, so a
 * wide interval may reach past its slice into a neighbour or past the
 * viewBox edge (honest extent — never clamped to the slice and never
 * clamped to the parent bar's axis; the consumer passes the plain
 * unclamped centre). Like any SVG fragment it must be rendered
 * inside an `<svg>` context (the parent chart's root) — its `<title>` and
 * shape semantics only exist in the SVG namespace.
 */

import type { JSX } from "react";

import {
  OVERLAY_INK,
  OVERLAY_STROKE_WIDTH,
  WHISKER_CAP_LENGTH,
  formatPercentRange,
  roundSvg,
} from "./svgSupport";

/**
 * The epistemic-uncertainty whisker glyph (see top-of-file doc).
 *
 * Wire-field mapping for P11–P14: one whisker per outcome category, fed
 * from the same-position entries of `PerMap.interval_low` and
 * `PerMap.interval_high` (length-4 vectors in OUTCOME_LABELS order, or
 * null when `intervals_present` is false).
 *
 * @param props.centreX - Axis position (viewBox units) of the whisker's
 *   midpoint — the centre of the bar segment this whisker annotates.
 * @param props.intervalLow - Probability of the lower interval endpoint,
 *   or null to render nothing (nullable = not computed, never zero).
 * @param props.intervalHigh - Probability of the upper interval endpoint,
 *   or null to render nothing.
 * @param props.unitsPerProbability - Axis scale: how many viewBox units
 *   one probability point spans (e.g. the bar's viewBox width).
 * @param props.y - Vertical centre line of the whisker in viewBox units.
 * @returns A `<g>` with the stable `data-interval-whiskers` attribute and an
 *   SVG `<title>` ("range 37–63%" style, whole percents rounded outward) plus
 *   the main line and two perpendicular cap lines, or null when either
 *   endpoint is null. Must be rendered within an `<svg>` context.
 * @throws Nothing (pure layout over the given values).
 */
export function IntervalWhiskers({
  centreX,
  intervalLow,
  intervalHigh,
  unitsPerProbability,
  y,
}: IntervalWhiskersProps): JSX.Element | null {
  if (intervalLow === null || intervalHigh === null) {
    return null;
  }
  const low = Math.min(intervalLow, intervalHigh);
  const high = Math.max(intervalLow, intervalHigh);
  const halfSpan = ((high - low) / 2) * unitsPerProbability;
  const x1 = roundSvg(centreX - halfSpan);
  const x2 = roundSvg(centreX + halfSpan);
  const capHalf = WHISKER_CAP_LENGTH / 2;
  return (
    <g data-interval-whiskers>
      <title>{`range ${formatPercentRange(low, high)}`}</title>
      <line
        x1={x1}
        y1={roundSvg(y)}
        x2={x2}
        y2={roundSvg(y)}
        style={{ stroke: OVERLAY_INK }}
        strokeWidth={OVERLAY_STROKE_WIDTH}
      />
      <line
        x1={x1}
        y1={roundSvg(y - capHalf)}
        x2={x1}
        y2={roundSvg(y + capHalf)}
        style={{ stroke: OVERLAY_INK }}
        strokeWidth={OVERLAY_STROKE_WIDTH}
      />
      <line
        x1={x2}
        y1={roundSvg(y - capHalf)}
        x2={x2}
        y2={roundSvg(y + capHalf)}
        style={{ stroke: OVERLAY_INK }}
        strokeWidth={OVERLAY_STROKE_WIDTH}
      />
    </g>
  );
}

/** Props of the interval-whisker glyph (see component doc). */
export interface IntervalWhiskersProps {
  /**
   * Axis position (viewBox units) of the whisker's midpoint — normally the
   * centre of the bar segment this whisker annotates.
   */
  centreX: number;
  /**
   * Probability of the lower interval endpoint (0..1), or null to render
   * nothing. Wire source: one entry of `PerMap.interval_low`.
   */
  intervalLow: number | null;
  /**
   * Probability of the upper interval endpoint (0..1), or null to render
   * nothing. Wire source: one entry of `PerMap.interval_high`.
   */
  intervalHigh: number | null;
  /**
   * Axis scale: viewBox units spanned by one probability point (the
   * whisker's full span is `(high − low) × unitsPerProbability`, centred
   * on `centreX`).
   */
  unitsPerProbability: number;
  /**
   * Vertical centre line of the whisker in viewBox units (the main line
   * sits at this y; the perpendicular caps extend ±cap-half around it).
   */
  y: number;
}
