/*
 * VetoSensitivityIndicator.tsx — the compact per-row veto-sensitivity glyph
 * for the P11 fixture-list screen (roadmap P11; presentation_layer.md §7.1:
 * "a compact indicator of veto sensitivity, from `mean_band_width`. A match
 * whose outcome hinges on the veto should be visibly distinct at a glance.").
 *
 * ## Encoding (assumption 3, approved) — a purpose-built scalar glyph
 *
 * `mean_band_width` is a single scalar in probability space (domain ~[0, 1],
 * the mean of per-veto band widths), not the vector/pair shape any P10 chart
 * primitive consumes, so this indicator is intentionally new UI rather than a
 * reuse of `FourWayDistributionBar` / `ScorelineDistributionBar` /
 * `BandExtent` / `IntervalWhiskers`. It uses a different shape vocabulary
 * from those distribution charts on purpose: a short horizontal fill-bar plus
 * a discrete level word, sized for a glance down a list, never a chart.
 *
 *   1. PRIMARY channel (position/extent, per §9's "extent, not annotated as
 *      text"): the fill length of the bar is `clamp(meanBandWidth, 0, 1)`
 *      of the track. Wider fill = more veto-sensitive.
 *   2. SECOND channel (text, so colour/fill is never the sole carrier): a
 *      discrete level word derived from two thresholds (below), plus the
 *      raw value exposed to assistive tech via the glyph's `aria-label`
 *      ("Veto sensitivity: moderate, mean band width 0.20"). The level word
 *      is `aria-hidden` because the `aria-label` already contains it, so a
 *      screen reader hears the description once, not twice.
 *
 * ## Uncalibrated-threshold caveat (assumption 3, MUST be revisited)
 *
 * Every fixture in the committed P7b corpus has `mean_band_width` fixed at
 * exactly 0.2 (checked across all `tests/fixtures/presentation/*.json`), so
 * there is NO real spread to calibrate a threshold against — the same trap
 * P10 flagged for overtime segment size. The two cut points below
 * (`0.15` low/moderate, `0.35` moderate/high) are therefore a documented,
 * provisional, evenly-spaced split of the [0, 1] domain, chosen so today's
 * uniform 0.2 data reads as "moderate" and so the three levels are exercised
 * by tests. They are NOT empirically derived and must be revisited once real
 * (non-fixture) artifacts carry a range of `mean_band_width` values; the
 * `SENSITIVITY_*` constants below are the single place to change.
 *
 * ## Token decision (plan item 9)
 *
 * No new tokens were added. The glyph reuses existing semantic tokens —
 * `--vct-color-border` (mapped to Tailwind `bg-border`) for the track and
 * `--vct-color-text-muted` (mapped to `bg-muted`) for the fill — because
 * extent/length is the primary channel and the level word is the second, so
 * no new colour needs to carry meaning. `--vct-color-accent` is deliberately
 * NOT spent here (reserved for the ranked veto list, §9), and the team-a/b
 * and regulation/overtime tokens are not repurposed. `tokens.css` /
 * `tokens.md` are therefore untouched by this milestone.
 */

import type { JSX } from "react";

/** Props of the veto-sensitivity indicator (see component doc). */
export interface VetoSensitivityIndicatorProps {
  /**
   * `overall.veto_sensitivity.mean_band_width`: the mean per-veto band width
   * in probability space (domain ~[0, 1]). The only prop, per §7.1.
   */
  meanBandWidth: number;
}

/** Discrete sensitivity bands exposed as the textual second channel. */
export type VetoSensitivityLevel = "low" | "moderate" | "high";

/**
 * Upper bound (exclusive) of the "low" band. Provisional/uncalibrated — see
 * the top-of-file caveat.
 */
export const SENSITIVITY_LOW_UPPER_BOUND = 0.15;

/**
 * Upper bound (exclusive) of the "moderate" band; values at or above this are
 * "high". Provisional/uncalibrated — see the top-of-file caveat.
 */
export const SENSITIVITY_MODERATE_UPPER_BOUND = 0.35;

/**
 * Maps `mean_band_width` to a discrete sensitivity level using the
 * provisional thresholds documented at the top of this file.
 *
 * @param meanBandWidth - The mean per-veto band width (~[0, 1]); a
 *   non-finite value cannot be classified visually and is reported as
 *   "moderate" so the glyph stays neutral rather than claiming an extreme.
 * @returns `"low"` below 0.15, `"moderate"` below 0.35, `"high"` at or above
 *   0.35.
 * @throws Nothing.
 */
export function vetoSensitivityLevel(
  meanBandWidth: number,
): VetoSensitivityLevel {
  if (!Number.isFinite(meanBandWidth)) {
    return "moderate";
  }
  if (meanBandWidth < SENSITIVITY_LOW_UPPER_BOUND) {
    return "low";
  }
  if (meanBandWidth < SENSITIVITY_MODERATE_UPPER_BOUND) {
    return "moderate";
  }
  return "high";
}

/**
 * Clamps a value into [0, 1], mapping a non-finite value to 0 so the visual
 * fill width is always a valid CSS percentage.
 *
 * @param value - The value to clamp.
 * @returns `value` bounded to [0, 1], or 0 when `value` is not finite.
 * @throws Nothing.
 */
function clamp01(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.min(1, Math.max(0, value));
}

/**
 * Renders the compact veto-sensitivity indicator (see the top-of-file
 * encoding and caveat).
 *
 * @param props.meanBandWidth - `overall.veto_sensitivity.mean_band_width`
 *   for the fixture.
 * @returns A `<span>` containing a track/fill bar whose fill is
 *   `clamp(meanBandWidth, 0, 1)` of the track width, plus the level word.
 *   The bar carries `role="img"` with an `aria-label` naming the level and
 *   the raw value (e.g. "Veto sensitivity: moderate, mean band width 0.20"),
 *   so the scalar is available to assistive tech — never a `title`-only
 *   fallback.
 * @throws Nothing — the level and clamp helpers cannot throw.
 */
export function VetoSensitivityIndicator({
  meanBandWidth,
}: VetoSensitivityIndicatorProps): JSX.Element {
  const level = vetoSensitivityLevel(meanBandWidth);
  const fillPercent = Math.round(clamp01(meanBandWidth) * 100);
  const accessibleLabel = `Veto sensitivity: ${level}, mean band width ${meanBandWidth.toFixed(2)}`;

  return (
    <span className="inline-flex items-center gap-2">
      <span
        role="img"
        aria-label={accessibleLabel}
        className="h-1.5 w-16 shrink-0 overflow-hidden rounded-full bg-border"
      >
        <span
          aria-hidden="true"
          className="block h-full rounded-full bg-muted"
          style={{ width: `${fillPercent}%` }}
        />
      </span>
      <span aria-hidden="true" className="text-xs text-muted">
        {level}
      </span>
    </span>
  );
}
