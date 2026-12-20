/*
 * ScaleCaveat.tsx — the "How much to trust it" section of the methodology
 * page (P21b, D6).
 */

import type { JSX } from "react";

import type { MetricsSummaryV1 } from "./metricsSummary";

/** The fixed `id` the section's `aria-labelledby` points at. */
export const SCALE_HEADING_ID = "methodology-scale";

/** Props of the scale caveat (see component doc). */
export interface ScaleCaveatProps {
  /** The narrowed summary, or `null` for the `{}` empty state. */
  summary: MetricsSummaryV1 | null;
}

/**
 * Renders the scale caveat, with numbers when the summary is present and
 * a numberless variant when it is `{}`.
 *
 * @param props.summary - The narrowed summary or `null`.
 * @returns A `<section aria-labelledby data-scale-caveat>` with an `<h2>`
 *   and one paragraph. The SE percentage is formatted from the artifact's
 *   Python-derived value — never a hard-coded "11".
 * @throws Nothing — `summary` is already narrowed, or `null`.
 */
export function ScaleCaveat({ summary }: ScaleCaveatProps): JSX.Element {
  return (
    <section aria-labelledby={SCALE_HEADING_ID} data-scale-caveat>
      <h2 id={SCALE_HEADING_ID} className="text-lg font-semibold">
        How much to trust it
      </h2>
      {summary === null ? (
        <p className="text-sm text-muted">
          The model is trained on a limited number of professional
          matches, so its forecasts carry real uncertainty and small
          differences between teams should not be over-read.
        </p>
      ) : (
        <p className="text-sm text-muted">
          The series comparison rests on {summary.series.n_eval} held-out
          series and {summary.per_map.n_eval} held-out maps. At that size the
          standard error on match accuracy is about ±
          {Math.round(summary.series.match_accuracy_se * 100)} percentage
          points, wide enough that the difference above is encouraging, not
          established.
        </p>
      )}
    </section>
  );
}
