/*
 * VetoScorelineDetail.tsx — the scoreline distribution section for the P13b
 * Tier C expanded per-veto detail (roadmap P13b; presentation_layer.md §7.2
 * Tier C "Expanded": "this veto's own scoreline distribution").
 *
 * ## No bands (decision 7)
 *
 * `RankedVeto` carries no `veto_sensitivity` of its own — the
 * `unweighted_band_low`/`high` bands and `mean_band_width` are a Tier-A
 * (`OverallResult`) construct only. This section therefore calls the P10
 * `ScorelineDistributionBar` with only `probabilities` and `labels`; the
 * optional `bandLow`/`bandHigh` props stay undefined and no
 * `MARGINAL_BANDS_CAPTION`-style caption is rendered, because there is no
 * band whose meaning needs explaining. A short visible label names the
 * section, parallel to `SeriesDistributionChart`'s "Series scoreline
 * distribution" line, so a bare chart with no other context is still
 * identifiable.
 *
 * ## Positional labels (fixture-level, identical for every veto)
 *
 * `labels` is the fixture's `scoreline_labels` array — parallel to
 * `outcome_order` and identical for every veto of that fixture because
 * `best_of` is fixed — supplied by the caller (`RankedVetoDetail`) so the
 * sub-component stays narrowly propped and independently testable.
 */

import type { JSX } from "react";

import { ScorelineDistributionBar } from "../charts";

/** Props of the scoreline-distribution section of a ranked veto's detail. */
export interface VetoScorelineDetailProps {
  /**
   * `RankedVeto.series_probabilities`: this veto's exact M30 recursion
   * scoreline distribution, in `outcome_order` position order (never
   * re-sorted). Must be parallel to `labels`.
   */
  probabilities: number[];
  /**
   * `fixture.scoreline_labels`: the display label per scoreline category,
   * read positionally and parallel to `probabilities`.
   */
  labels: string[];
}

/**
 * The visible section label, kept as an exported constant so the composing
 * test can assert on the exact copy (the `MARGINAL_BANDS_CAPTION` /
 * `INTERVALS_ABSENT_NOTE` precedent).
 */
export const VETO_SCORELINE_LABEL = "This veto's scoreline distribution";

/**
 * Renders one ranked veto's scoreline distribution (see the top-of-file
 * notes).
 *
 * @param props.probabilities - This veto's scoreline probabilities, in
 *   `outcome_order` position order.
 * @param props.labels - The parallel `scoreline_labels` tick labels.
 * @returns A `<figure>` whose chart is a band-less `ScorelineDistributionBar`
 *   and whose `<figcaption>` carries `VETO_SCORELINE_LABEL` as visible text.
 * @throws Error — propagated from `ScorelineDistributionBar`, which fails
 *   loudly when `probabilities` is empty or when `labels` is not parallel to
 *   it.
 */
export function VetoScorelineDetail({
  probabilities,
  labels,
}: VetoScorelineDetailProps): JSX.Element {
  return (
    <figure className="flex flex-col gap-2">
      <ScorelineDistributionBar probabilities={probabilities} labels={labels} />
      <figcaption className="text-base font-medium">
        {VETO_SCORELINE_LABEL}
      </figcaption>
    </figure>
  );
}
