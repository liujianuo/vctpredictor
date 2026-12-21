/*
 * ScorelineDistributionBar.tsx — the scoreline distribution bar chart
 * (roadmap P10; presentation_layer.md §7.2 Tier A's series distribution,
 * §9 "no manufactured drama").
 *
 * Renders one vertical bar per `outcome_order` entry, height proportional
 * to the corresponding `series_probabilities` entry, with
 * `scoreline_labels` as tick labels beneath each bar. Consumed from P11
 * onward: Tier A's overall chart reads `OverallResult
 * .series_probabilities` against the hoisted `outcome_order` and its
 * parallel `scoreline_labels`; a ranked veto's expanded view (Tier C)
 * reads its own `series_probabilities` into the same component — same
 * component, different source field.
 *
 * ## Layout (plan item 5's orientation call — recorded)
 *
 * Vertical bars (height ∝ probability, linear [0, 1] axis) labelled
 * underneath: the conventional distribution-histogram shape, and the shape
 * that leaves room for `BandExtent` overlays drawn as vertical soft
 * regions above/around each bar top.
 *
 * ## Band extent overlay
 *
 * When `bandLow`/`bandHigh` arrays are supplied, one `BandExtent` region
 * per bar is drawn spanning the band's probability range on the bar axis —
 * the veto-driven structural spread (`veto_sensitivity
 * .unweighted_band_low`/`high`), marginal per scoreline category and
 * visually a soft region, never a hard error bar (distinct from the
 * epistemic `IntervalWhiskers` glyph; §7.2 keeps the two uncertainty
 * treatments visually distinct).
 *
 * ## Bar colour
 *
 * Bars are painted with `--vct-color-regulation` (a neutral gray — the
 * quiet, majority-mass token) as neutral ink for the probability mass; the
 * scoreline bars are a distribution, not an A/B or regulation/OT channel
 * encoding, so no team colour is spent on them (colouring by winning side
 * would require deriving the winner from `outcome_order`, which the
 * contract forbids in the frontend). The A/B attribution of each scoreline
 * is legible from the label and the series headline `p_a_wins_series`.
 *
 * ## Positional indexing (decision D / §6 contract rule — load-bearing)
 *
 * Bars are laid out strictly in `outcome_order` index order with labels
 * read positionally from the same index — never re-derived or re-sorted by
 * probability magnitude. A test pins this against a deliberately
 * non-monotonic vector.
 *
 * ## Responsiveness
 *
 * The root is an `<svg viewBox>` with `width: 100%`/`height: auto` and no
 * DOM measurement (server-renderable, decision C). The viewBox width is
 * computed from the bar count so bars keep a fixed slot pitch; heights use
 * the fixed linear [0, 1] probability axis.
 */

import type { JSX } from "react";

import { BandExtent } from "./BandExtent";
import {
  CHART_FONT_SIZE,
  SCORELINE_BAR_WIDTH,
  SCORELINE_BASELINE_Y,
  SCORELINE_LABEL_Y,
  SCORELINE_SLOT_WIDTH,
  SCORELINE_VIEWBOX_HEIGHT,
  roundSvg,
} from "./svgSupport";

/** Distance (viewBox units) between the baseline and the y=1.0 top. */
const MAX_BAR_HEIGHT = 70;

/**
 * Maps a probability to its bar-top y position on the linear [0, 1] axis.
 *
 * @param probability - The bar's probability in [0, 1].
 * @returns The y (viewBox units) of the bar top: baseline at probability
 *   0, top of the axis (baseline − MAX_BAR_HEIGHT) at probability 1;
 *   inputs outside [0, 1] are clamped into that range defensively.
 * @throws Nothing.
 */
function yOfProbability(probability: number): number {
  const clamped = Math.min(Math.max(probability, 0), 1);
  return SCORELINE_BASELINE_Y - clamped * MAX_BAR_HEIGHT;
}

/**
 * The scoreline distribution bar chart (see top-of-file doc).
 *
 * Wire-field mapping for P11–P14: pass `overall.series_probabilities` (or
 * a ranked veto's `series_probabilities`) as `probabilities`,
 * `scoreline_labels` as `labels`, and
 * `overall.veto_sensitivity.unweighted_band_low`/`high` as `bandLow`/
 * `bandHigh` when the spread should be drawn (parallel arrays of length
 * `best_of_int + 1`, indexed against the hoisted `outcome_order`).
 *
 * @param props.probabilities - The series scoreline probabilities, one
 *   per `outcome_order` entry, in that fixed positional order (never
 *   re-sorted). Length must equal `labels.length`.
 * @param props.labels - `scoreline_labels`, read positionally from the
 *   same index as `probabilities`; rendered as the tick label under each
 *   bar (always present — these are contract-guaranteed strings).
 * @param props.bandLow - Optional lower band endpoints, parallel to
 *   `probabilities`. Wire source:
 *   `veto_sensitivity.unweighted_band_low`. When supplied, `bandHigh`
 *   must be supplied too, with equal length.
 * @param props.bandHigh - Optional upper band endpoints, parallel to
 *   `probabilities`. Wire source:
 *   `veto_sensitivity.unweighted_band_high`.
 * @param props.highlightIndex - Optional index of the actual outcome to
 *   mark; null/undefined marks nothing. Must be an integer in `0..n-1`.
 * @returns An `<svg>` element with one bar (and optional band region) per
 *   index plus the tick labels; band regions carry "spread …" <title>
 *   fallbacks. The highlighted bar carries `data-actual-score="true"`, a
 *   text-coloured outline stroke and a bolder tick label.
 * @throws Error — when `probabilities` is empty, when `labels.length` does
 *   not match `probabilities.length`, when `highlightIndex` is not an
 *   integer in `0..n-1`, or when exactly one of `bandLow`/`bandHigh` is
 *   supplied or their lengths do not match (a mismatched overlay would
 *   silently drop or misalign data, so it fails loudly instead).
 */
export function ScorelineDistributionBar({
  probabilities,
  labels,
  bandLow,
  bandHigh,
  highlightIndex,
}: ScorelineDistributionBarProps): JSX.Element {
  const n = probabilities.length;
  if (n === 0) {
    throw new Error(
      "ScorelineDistributionBar: probabilities must contain at least one scoreline",
    );
  }
  if (labels.length !== n) {
    throw new Error(
      `ScorelineDistributionBar: labels (${labels.length}) and probabilities (${n}) must be parallel arrays of equal length`,
    );
  }
  if (
    highlightIndex !== undefined &&
    highlightIndex !== null &&
    (!Number.isInteger(highlightIndex) ||
      highlightIndex < 0 ||
      highlightIndex >= n)
  ) {
    throw new Error(
      `ScorelineDistributionBar: highlightIndex (${highlightIndex}) out of range for ${n} scorelines`,
    );
  }
  const hasBands = bandLow !== undefined || bandHigh !== undefined;
  if (hasBands && (bandLow === undefined || bandHigh === undefined)) {
    throw new Error(
      "ScorelineDistributionBar: bandLow and bandHigh must be supplied together",
    );
  }
  if (hasBands && (bandLow!.length !== n || bandHigh!.length !== n)) {
    throw new Error(
      `ScorelineDistributionBar: band arrays (${bandLow!.length}, ${bandHigh!.length}) must be parallel to probabilities (${n})`,
    );
  }

  const viewBoxWidth = n * SCORELINE_SLOT_WIDTH;
  const indexes = probabilities.map((_, i) => i);

  return (
    <svg
      viewBox={`0 0 ${viewBoxWidth} ${SCORELINE_VIEWBOX_HEIGHT}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: "block", width: "100%", height: "auto" }}
    >
      {indexes.map((i) => {
        const probability = probabilities[i];
        const centreX = (i + 0.5) * SCORELINE_SLOT_WIDTH;
        const barX = centreX - SCORELINE_BAR_WIDTH / 2;
        const barTop = yOfProbability(probability);
        const barHeight = roundSvg(SCORELINE_BASELINE_Y - barTop);
        const label = labels[i];
        const isHighlight = i === highlightIndex;
        return (
          <g key={i}>
            {hasBands ? (
              <BandExtent
                x={barX}
                width={SCORELINE_BAR_WIDTH}
                yTop={roundSvg(yOfProbability(bandHigh![i]))}
                yBottom={roundSvg(yOfProbability(bandLow![i]))}
                bandLow={bandLow![i]}
                bandHigh={bandHigh![i]}
              />
            ) : null}
            <rect
              x={roundSvg(barX)}
              y={roundSvg(barTop)}
              width={SCORELINE_BAR_WIDTH}
              height={barHeight}
              data-actual-score={isHighlight ? "true" : undefined}
              style={{
                fill: "var(--vct-color-regulation)",
                ...(isHighlight
                  ? {
                      stroke: "var(--vct-color-text)",
                      strokeWidth: 1.5,
                    }
                  : {}),
              }}
            />
            <text
              x={roundSvg(centreX)}
              y={SCORELINE_LABEL_Y}
              textAnchor="middle"
              style={{ fill: "var(--vct-color-text)" }}
              fontSize={CHART_FONT_SIZE}
              fontWeight={isHighlight ? 600 : undefined}
            >
              {label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** Props of the scoreline distribution bar chart (see component doc). */
export interface ScorelineDistributionBarProps {
  /**
   * The series scoreline probabilities, one per `outcome_order` entry, in
   * that fixed positional order (never re-sorted). Wire source:
   * `overall.series_probabilities` or a ranked veto's
   * `series_probabilities`. Length must equal `labels.length`.
   */
  probabilities: number[];
  /**
   * `scoreline_labels`, read positionally from the same index as
   * `probabilities`; rendered as the tick label under each bar (always
   * present — contract-guaranteed derived strings).
   */
  labels: string[];
  /**
   * Optional lower band endpoints, parallel to `probabilities`. Wire
   * source: `veto_sensitivity.unweighted_band_low`. Must be supplied
   * together with `bandHigh`, with equal length.
   */
  bandLow?: number[];
  /**
   * Optional upper band endpoints, parallel to `probabilities`. Wire
   * source: `veto_sensitivity.unweighted_band_high`. Must be supplied
   * together with `bandLow`, with equal length.
   */
  bandHigh?: number[];
  /**
   * Index of the actual outcome to mark; null/undefined marks nothing.
   * Must be an integer in `0..probabilities.length - 1`.
   */
  highlightIndex?: number | null;
}
