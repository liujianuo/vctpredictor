/*
 * PastForecastsSection.tsx — the "How past forecasts were made" and "The
 * model retrains daily" sections of the methodology page (P34).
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
 * Renders the "How past forecasts were made" methodology section.
 *
 * @returns A `<section id="past-forecasts">` with an `<h2>` and five
 *   explanatory paragraphs covering the day-before cutoff, the live log
 *   contract, the retrospective Champions backfill, the December 2026
 *   re-forecast with an updated model, and the absent bands.
 * @throws Nothing — pure static copy.
 */
export function PastForecastsSection(): JSX.Element {
  const headingId = `${PAST_FORECASTS_ID}-heading`;
  return (
    <section id={PAST_FORECASTS_ID} aria-labelledby={headingId}>
      <h2 id={headingId} className="text-lg font-semibold">
        How past forecasts were made
      </h2>
      <p className="text-sm text-muted">
        Each finished match in the results list is shown next to the
        forecast the model made before it was played. The result itself is
        never used to make or adjust that forecast.
      </p>
      <p className="text-sm text-muted">
        Live forecasts are logged every time the site updates. The one
        shown is the last forecast logged before the match&apos;s scheduled
        start, and the log is append-only, so a forecast cannot be
        rewritten after the fact.
      </p>
      <p className="text-sm text-muted">
        Valorant Champions 2026 finished before the site tracked matches
        live, so its forecasts were made afterwards, in December 2026, and
        are marked Retrospective. To keep them honest, the model was
        retrained once per match day using only matches played before that
        day: the cutoff is midnight UTC at the start of the match day. A
        match on 18 October was predicted by a model that had seen matches
        up to 17 October and nothing later, and team and map statistics
        used the same cutoff.
      </p>
      <p className="text-sm text-muted">
        In December 2026 the Champions forecasts were made again with an
        updated model, using the same day-before rule. It adds an input for how
        strong each team&apos;s league is, estimated from earlier matches between
        leagues, and it is still trained on 2026 matches from every league.
        The earlier forecasts stay in the log; the site shows the newer ones.
        Champions 2026 matches were part of the data used to choose the
        updated model, so these forecasts are not a fully independent test.
      </p>
      <p className="text-sm text-muted">
        Retrospective forecasts carry no uncertainty bands, because the
        bootstrap refits that produce the bands were not repeated for
        every match day.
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
        Once a day the site checks for newly finished tracked matches. If
        there are any, the model is refitted to include them. The new model
        replaces the old one only if every component trains cleanly and its
        accuracy on held-out matches has not got worse beyond a small
        tolerance; otherwise the previous model stays in use.
      </p>
      <p className="text-sm text-muted">
        Retraining never changes a forecast that has already been logged: a
        finished match is always judged against the forecast made before
        it.
      </p>
    </section>
  );
}
