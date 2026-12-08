/*
 * time.ts — shared date/time helpers for the presentation frontend (P16).
 *
 * These helpers were moved out of `components/fixtures/FixtureTimestamp.tsx`
 * (P11) so the P16 stale-artifact banner can reuse the same naive-string
 * interpretation without duplicating it. The wire corpus ships ISO-8601
 * strings with NO timezone offset (e.g. `"2026-09-13T10:00:00"` for
 * `scheduled_at`, and `"2026-09-01T00:00:00"` for `generated_at`).
 * ECMAScript reads an offset-less string as LOCAL time, which would silently
 * defeat the corpus's intended UTC interpretation; `parseNaiveUtc` therefore
 * treats offset-less inputs as UTC.
 */

/**
 * True when an ISO-8601 string already carries an explicit timezone
 * designator (`Z`, `z`, or `±HH:MM` / `±HHMM`), i.e. when appending a UTC
 * designator would be wrong.
 *
 * @param value - The trimmed ISO-8601 string to inspect.
 * @returns True when `value` ends in an explicit offset designator.
 * @throws Nothing.
 */
function hasExplicitOffset(value: string): boolean {
  return /(?:[zZ]|[+-]\d{2}:?\d{2})$/.test(value);
}

/**
 * Parses an ISO-8601 wire string into an instant, interpreting offset-less
 * strings as UTC rather than the browser's local time (see the top-of-file
 * note). This is the single parsing rule shared by `FixtureTimestamp` and
 * the P16 stale-artifact banner, so the two can never disagree about what
 * `"2026-09-01T00:00:00"` means.
 *
 * @param value - The raw ISO-8601 string (may be malformed or empty).
 * @returns The parsed `Date`, or null when no candidate form parses to a
 *   valid instant (including the empty string and pure garbage). Date-only
 *   inputs (`YYYY-MM-DD`) are accepted and read as midnight UTC.
 * @throws Nothing — invalid input yields null rather than an exception, so
 *   callers degrade to a raw-string fallback.
 */
export function parseNaiveUtc(value: string): Date | null {
  const trimmed = value.trim();
  if (trimmed === "") {
    return null;
  }
  const candidates: string[] = [];
  if (hasExplicitOffset(trimmed)) {
    candidates.push(trimmed);
  } else {
    candidates.push(`${trimmed}Z`);
    // Date-only convenience: "2026-09-13Z" is invalid, so fall back to a
    // midnight-UTC date-time form.
    if (/^\d{4}-\d{2}-\d{2}$/.test(trimmed)) {
      candidates.push(`${trimmed}T00:00:00Z`);
    }
  }
  for (const candidate of candidates) {
    const instant = new Date(candidate);
    if (!Number.isNaN(instant.getTime())) {
      return instant;
    }
  }
  return null;
}

/**
 * Formats an instant as the locale-independent `YYYY-MM-DD` date label used
 * by the stale banner (so the banner's date never depends on the runtime
 * locale). Hand-built from `toISOString()` (an intrinsic method independent
 * of locale and timezone) rather than `Intl`.
 *
 * @param instant - A valid `Date` whose calendar date is wanted.
 * @returns The `YYYY-MM-DD` date portion of the instant's UTC rendering.
 * @throws RangeError — `Date.prototype.toISOString` throws for an invalid
 *   date; callers must pass a `Date` already known to be valid (e.g. one
 *   returned non-null from `parseNaiveUtc`).
 */
export function formatUtcDate(instant: Date): string {
  return instant.toISOString().slice(0, 10);
}

/**
 * Formats an instant as the locale-independent `YYYY-MM-DD HH:MM` UTC
 * date-time label used by the P25 freshness line. Hand-built from
 * `toISOString()` (an intrinsic method independent of locale and
 * timezone) rather than `Intl`, exactly like `formatUtcDate` but with
 * the hour and minute included.
 *
 * @param instant - A valid `Date` whose UTC date-time is wanted.
 * @returns The `YYYY-MM-DD HH:MM` UTC rendering.
 * @throws RangeError — `Date.prototype.toISOString` throws for an
 *   invalid date; callers must pass a `Date` already known to be valid
 *   (e.g. one returned non-null from `parseNaiveUtc`).
 */
export function formatUtcDateTime(instant: Date): string {
  return instant.toISOString().slice(0, 16).replace("T", " ");
}
