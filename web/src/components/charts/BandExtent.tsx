/*
 * BandExtent.tsx — the veto-driven structural-spread overlay sub-primitive
 * (roadmap P10; presentation_layer.md §7.2's first uncertainty component,
 * from `veto_sensitivity.unweighted_band_low`/`high`).
 *
 * Renders a translucent shaded REGION spanning `[bandLow, bandHigh]` along
 * a bar's probability axis — the "marginal per category, not a joint
 * credible region" veto spread. Deliberately a soft region rather than a
 * hard error-bar glyph: it must not read as more precise than it is, and
 * it must stay structurally distinct from `IntervalWhiskers` (the
 * epistemic-CI I-beam), so P4's correctness constraint — structural swing
 * is never merged with epistemic width — is not blurred back in visually.
 * A test pins the structural difference (region rect with fill-opacity < 1
 * and no cap lines vs the whiskers' line + caps and no filled region).
 *
 * Consumed internally by `ScorelineDistributionBar` (one region per
 * scoreline bar, drawn over the bar), and exported standalone: a bare
 * probability + band pair may recur elsewhere before P16 closes the screen
 * set. Like any SVG fragment it must be rendered inside an `<svg>`
 * context (the parent chart's root) — its `<title>` and shape semantics
 * only exist in the SVG namespace.
 *
 * ## Geometry contract
 *
 * Decoupled from any one parent bar's coordinate system: the consumer maps
 * probabilities to axis positions and passes the resulting region box
 * (`x`, `width`, `yTop`, `yBottom`) plus the raw values for the <title>
 * fallback. For a vertical scoreline bar, `yTop` is the axis position of
 * the higher probability (bandHigh) and `yBottom` of the lower (bandLow);
 * for a hypothetical horizontal bar the same contract applies rotated.
 */

import type { JSX } from "react";

import {
  BAND_FILL_OPACITY,
  OVERLAY_INK,
  fmt2,
  roundSvg,
} from "./svgSupport";

/**
 * The translucent veto-band region glyph (see top-of-file doc).
 *
 * Wire-field mapping for P11–P14: one region per scoreline bar, fed from
 * the same-position entries of `OverallResult.veto_sensitivity
 * .unweighted_band_low` and `.unweighted_band_high` (parallel arrays of
 * length `best_of_int + 1`, indexed against the hoisted `outcome_order`).
 *
 * @param props.x - Left edge of the region in viewBox units (the parent
 *   bar's left edge).
 * @param props.width - Width of the region in viewBox units (the parent
 *   bar's width — the band is marginal per category, not a joint region).
 * @param props.yTop - Axis position of the region's top edge in viewBox
 *   units (the parent's mapping of the higher band endpoint; must be ≤
 *   `yBottom`).
 * @param props.yBottom - Axis position of the region's bottom edge in
 *   viewBox units (the parent's mapping of the lower band endpoint).
 * @param props.bandLow - Lower band probability (0..1), used only for the
 *   <title> numeric fallback.
 * @param props.bandHigh - Upper band probability (0..1), used only for the
 *   <title> numeric fallback.
 * @returns A `<g>` containing the translucent `<rect>` region with an SVG
 *   `<title>` ("spread 0.10–0.50" style, the §9 numeric fallback). Must be
 *   rendered within an `<svg>` context.
 * @throws Nothing (pure layout over the given values).
 */
export function BandExtent({
  x,
  width,
  yTop,
  yBottom,
  bandLow,
  bandHigh,
}: BandExtentProps): JSX.Element {
  const low = Math.min(bandLow, bandHigh);
  const high = Math.max(bandLow, bandHigh);
  // Defensive: a degenerate/inverted region renders as a zero-height rect
  // rather than painting upside down.
  const height = Math.max(0, roundSvg(yBottom) - roundSvg(yTop));
  return (
    <g>
      <title>{`spread ${fmt2(low)}–${fmt2(high)}`}</title>
      <rect
        x={roundSvg(x)}
        y={roundSvg(yTop)}
        width={roundSvg(width)}
        height={height}
        style={{ fill: OVERLAY_INK }}
        fillOpacity={BAND_FILL_OPACITY}
      />
    </g>
  );
}

/** Props of the band-extent region glyph (see component doc). */
export interface BandExtentProps {
  /**
   * Left edge of the region in viewBox units (normally the parent bar's
   * left edge).
   */
  x: number;
  /**
   * Width of the region in viewBox units (normally the parent bar's
   * width — the band is marginal per category, never a joint region).
   */
  width: number;
  /**
   * Axis position of the region's top edge in viewBox units (the parent's
   * mapping of the higher band endpoint). Must be ≤ `yBottom`.
   */
  yTop: number;
  /**
   * Axis position of the region's bottom edge in viewBox units (the
   * parent's mapping of the lower band endpoint).
   */
  yBottom: number;
  /**
   * Lower band probability (0..1) for the <title> fallback. Wire source:
   * one entry of `veto_sensitivity.unweighted_band_low`.
   */
  bandLow: number;
  /**
   * Upper band probability (0..1) for the <title> fallback. Wire source:
   * one entry of `veto_sensitivity.unweighted_band_high`.
   */
  bandHigh: number;
}
