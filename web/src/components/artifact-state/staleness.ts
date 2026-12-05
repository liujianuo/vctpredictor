/*
 * staleness.ts — pure staleness logic for the P16 stale-artifact banner
 * (plan item 2). No React, no DOM: every function here is a pure function of
 * its arguments, so the cutoff and the wording are unit-testable in isolation
 * and shareable between the client banner and its tests.
 */

import { formatUtcDate, parseNaiveUtc } from "@/time";

/**
 * How many days old an artifact may be before the frontend warns the viewer
 * that its predictions may be out of date. Staleness is `>` this value, never
 * `>=`, so an artifact exactly 14 days old is still fresh.
 *
 * Under decision F the pipeline refreshes weekly: one late run (8–13 days) is
 * normal jitter, while two missed weekly runs mean something is broken and
 * the reader should be told. This is intentionally DIFFERENT from the Python
 * corpus test's `STALE_CUTOFF_DAYS = 30`
 * (`tests/test_presentation_fixture_corpus.py:72`): that constant only
 * guarantees the `edge_stale_generated_at` fixture is well in the past when
 * the corpus is built. Anything older than 30 days is also older than 14, so
 * the two cutoffs cannot disagree on the committed corpus.
 */
export const STALE_AFTER_DAYS = 14;

/** Milliseconds per day, the unit of the staleness cutoff. */
const MS_PER_DAY = 24 * 60 * 60 * 1000;

/**
 * Decides whether an artifact's `generated_at` is stale as judged against the
 * viewer's clock (`nowMs`). The comparison is strict `>`: `now − generated`
 * must EXCEED `STALE_AFTER_DAYS`, so exactly 14 days is fresh.
 *
 * @param generatedAt - The artifact's `generated_at` ISO-8601 wire value
 *   (normally offset-less and read as UTC, via `parseNaiveUtc`).
 * @param nowMs - The viewer's current time in epoch milliseconds (normally
 *   `Date.now()`, but passed in so tests control it).
 * @returns True when the artifact is stale: the value cannot be parsed (a
 *   broken freshness signal is treated as stale so the page still warns), or
 *   `nowMs - generated` exceeds `STALE_AFTER_DAYS`. A future `generated_at`
 *   (clock skew) returns false.
 * @throws Nothing.
 */
export function isArtifactStale(generatedAt: string, nowMs: number): boolean {
  const instant = parseNaiveUtc(generatedAt);
  if (instant === null) {
    return true;
  }
  return nowMs - instant.getTime() > STALE_AFTER_DAYS * MS_PER_DAY;
}

/**
 * Builds the exact banner sentence for a stale artifact. Kept as a single
 * exported builder (rather than an inline template in the component) so tests
 * import the wording instead of copying it, and so a wording change lives in
 * one place.
 *
 * Two wordings exist:
 * - Parsable input: "These predictions were generated on {YYYY-MM-DD} UTC,
 *   {N} days ago. The automatic update may have stopped, so fixtures and
 *   forecasts may be out of date." `{N}` is the whole number of days rounded
 *   DOWN, and the date is the locale-independent `formatUtcDate` rendering.
 * - Unparseable input: the raw string is shown and the text says the
 *   generation time could not be read (a broken freshness signal still warns,
 *   rather than silently claiming freshness).
 *
 * @param generatedAt - The artifact's `generated_at` wire value.
 * @param nowMs - The viewer's current time in epoch milliseconds.
 * @returns The banner sentence for this input and clock.
 * @throws Nothing — `formatUtcDate` can throw `RangeError` for an invalid
 *   `Date`, but that path is unreachable here because it is only called with
 *   a `Date` `parseNaiveUtc` already accepted.
 */
export function staleBannerText(generatedAt: string, nowMs: number): string {
  const instant = parseNaiveUtc(generatedAt);
  if (instant === null) {
    return (
      `These predictions have a generation time that could not be read ` +
      `("${generatedAt}"). The automatic update may have stopped, so ` +
      `fixtures and forecasts may be out of date.`
    );
  }
  const days = Math.floor((nowMs - instant.getTime()) / MS_PER_DAY);
  const date = formatUtcDate(instant);
  return (
    `These predictions were generated on ${date} UTC, ${days} days ago. ` +
    `The automatic update may have stopped, so fixtures and forecasts may ` +
    `be out of date.`
  );
}
