/*
 * MapOutcomeList.tsx — the visible per-map outcome percentages with their
 * uncertainty ranges (P46, roadmap P46 / D4).
 *
 * Each per-map `FourWayDistributionBar` is followed by this list, so the
 * four outcome chances are always readable as text (including on phones,
 * where the SVG whisker <title> cannot be hovered). Values are formatted in
 * the frontend from wire numbers already validated by `loadArtifact.ts`:
 * turning `probabilities`, `interval_low` and `interval_high` into a display
 * string is formatting, not a derived quantity, and needs no contract change.
 *
 * ## Wire order, never re-sorted
 *
 * The four items follow the fixed wire order
 * `[A regulation, A overtime, B overtime, B regulation]` — the same order
 * `FourWayDistributionBar` uses. Labels use the result page's
 * `mapOutcomeLabel` phrasing, copied locally to avoid a sideways import.
 *
 * ## Null rule
 *
 * The list itself ALWAYS renders. Each item shows its point percentage; the
 * range in brackets renders only when BOTH interval tuples are non-null (if
 * only one is non-null the pair is treated as absent, matching
 * `IntervalWhiskers`). Null intervals add no brackets, dash or placeholder.
 *
 * ## Layout (390 px and up)
 *
 * A `<ul>` that is one item per line on mobile and a two-column, column-first
 * grid from `sm:` up: column 1 holds team A (regulation, overtime) and
 * column 2 team B (overtime, regulation), while DOM order stays wire order.
 * Each row flexes the label (left, may wrap) against the value (right,
 * `whitespace-nowrap` so "41% (38–44%)" never breaks). Only existing design
 * tokens are used; the range span uses `text-muted` so the point reads first.
 */

import type { JSX } from "react";

import { formatPercentRange, pct } from "../charts";

/** Props of the visible per-map outcome list (see component doc). */
export interface MapOutcomeListProps {
  /**
   * Four outcome probabilities in fixed wire order
   * `[A regulation, A overtime, B overtime, B regulation]`.
   */
  probabilities: [number, number, number, number];
  /**
   * Four lower interval endpoints in the same wire order, or null when no
   * intervals were computed for this map.
   */
  intervalLow: [number, number, number, number] | null;
  /**
   * Four upper interval endpoints in the same wire order, or null alongside
   * `intervalLow`.
   */
  intervalHigh: [number, number, number, number] | null;
  /** Team A's display name, used in the first two outcome labels. */
  teamAName: string;
  /** Team B's display name, used in the last two outcome labels. */
  teamBName: string;
}

/**
 * Returns the four outcome labels in fixed wire order
 * `[A regulation, A overtime, B overtime, B regulation]`, matching the
 * result page's `mapOutcomeLabel` phrasing.
 *
 * @param teamAName - Team A's display name.
 * @param teamBName - Team B's display name.
 * @returns The four label strings in wire order.
 * @throws Nothing.
 */
function mapOutcomeLabels(
  teamAName: string,
  teamBName: string,
): [string, string, string, string] {
  return [
    `${teamAName} in regulation`,
    `${teamAName} in overtime`,
    `${teamBName} in overtime`,
    `${teamBName} in regulation`,
  ];
}

/**
 * Renders the four visible outcome percentages for one map, each with its
 * uncertainty range in brackets when the map carries intervals (see the
 * top-of-file notes for wire order, null rule and layout).
 *
 * @param props.probabilities - Four outcome probabilities in fixed wire order.
 * @param props.intervalLow - Lower interval endpoints in the same order, or
 *   null when intervals were not computed.
 * @param props.intervalHigh - Upper interval endpoints, or null alongside
 *   `intervalLow`.
 * @param props.teamAName - Team A's display name for the A outcome labels.
 * @param props.teamBName - Team B's display name for the B outcome labels.
 * @returns A `<ul>` with four `data-map-outcome` `<li>` items in wire order;
 *   each value carries `data-outcome-range` on its range span only when both
 *   interval tuples are non-null.
 * @throws Nothing (pure display formatting over the given values).
 */
export function MapOutcomeList({
  probabilities,
  intervalLow,
  intervalHigh,
  teamAName,
  teamBName,
}: MapOutcomeListProps): JSX.Element {
  const labels = mapOutcomeLabels(teamAName, teamBName);
  const hasRanges = intervalLow !== null && intervalHigh !== null;
  return (
    <ul className="grid grid-cols-1 gap-x-6 gap-y-0.5 sm:grid-flow-col sm:grid-cols-2 sm:grid-rows-2">
      {labels.map((label, index) => {
        const range = hasRanges
          ? formatPercentRange(intervalLow[index], intervalHigh[index])
          : null;
        return (
          <li
            key={index}
            data-map-outcome
            className="flex items-baseline justify-between gap-2 text-sm"
          >
            <span className="min-w-0">{label}</span>
            <span className="whitespace-nowrap tabular-nums">
              {pct(probabilities[index])}
              {range === null ? null : (
                <span className="text-muted" data-outcome-range>{` (${range})`}</span>
              )}
            </span>
          </li>
        );
      })}
    </ul>
  );
}
