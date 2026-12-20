/*
 * PastForecastsSection.tsx — the "How forecasts are made" and "The model
 * retrains daily" sections of the methodology page (P34, P38 copy).
 *
 * `PAST_FORECASTS_ID` is the anchor target the home Results legend and
 * every result match page link to.
 */

import type { JSX } from "react";

/** The fixed `id` of the past-forecasts section (the link anchor). */
export const PAST_FORECASTS_ID = "past-forecasts";

/** The fixed `id` of the daily-retrain section. */
export const DAILY_RETRAIN_ID = "daily-retrain";

/**
 * Renders the "How forecasts are made" methodology section.
 *
 * @returns A `<section id="past-forecasts">` with an `<h2>` and three
 *   explanatory paragraphs covering the pre-match cutoff, the single
 *   forecast shown per match, and the append-only forecast log.
 * @throws Nothing — pure static copy.
 */
export function PastForecastsSection(): JSX.Element {
  const headingId = `${PAST_FORECASTS_ID}-heading`;
  return (
    <section id={PAST_FORECASTS_ID} aria-labelledby={headingId}>
      <h2 id={headingId} className="text-lg font-semibold">
        How forecasts are made
      </h2>
      <p className="text-sm text-muted">
        Every forecast is made before its match by a model trained only on
        matches completed before that match, and the team and map
        statistics it uses include only matches finished before the
        forecast.
      </p>
      <p className="text-sm text-muted">
        Each finished match in the results list is shown next to the
        forecast the model made before it was played. The result itself is
        never used to make or adjust that forecast.
      </p>
      <p className="text-sm text-muted">
        Each match shows one forecast: the latest one made before the match.
        Forecasts are kept in an append-only log, so a recorded forecast is
        never rewritten.
      </p>
    </section>
  );
}

/**
 * Renders the "The model retrains daily" methodology section.
 *
 * @returns A `<section id="daily-retrain">` with an `<h2>` and two
 *   explanatory paragraphs on the daily refit and forecast immutability.
 * @throws Nothing — pure static copy.
 */
export function DailyRetrainSection(): JSX.Element {
  const headingId = `${DAILY_RETRAIN_ID}-heading`;
  return (
    <section id={DAILY_RETRAIN_ID} aria-labelledby={headingId}>
      <h2 id={headingId} className="text-lg font-semibold">
        The model retrains daily
      </h2>
      <p className="text-sm text-muted">
        Once a day the site checks every tracked VCT event — the four
        leagues and the international events — for newly finished matches.
        If there are any, the model is refitted to include them. The new
        model replaces the old one only if every component trains cleanly
        and its accuracy on held-out matches has not got worse beyond a
        small tolerance; otherwise the previous model stays in use.
      </p>
      <p className="text-sm text-muted">
        Retraining never changes a forecast that has already been logged: a
        finished match is always judged against the forecast made before
        it.
      </p>
    </section>
  );
}
