"use client";

/*
 * FixtureTimestamp.tsx — decision-G timestamp rendering for the P11
 * fixture-list screen (roadmap P11; presentation_roadmap.md decision G;
 * presentation_layer.md §7.1 "scheduled time").
 *
 * ## The static-export hydration trap this component exists to avoid
 *
 * `Fixture.scheduled_at` is an ISO-8601 string with **no timezone offset**
 * in the P7b fixture corpus (e.g. `"2026-09-13T10:00:00"`). Decision G
 * requires that times be shown in the viewer's local timezone with the zone
 * abbreviation shown explicitly, but under `output: "export"` the page is
 * server-rendered (and shipped as HTML for the no-JavaScript case) while the
 * browser can only know the viewer's timezone at runtime. Formatting with
 * the local timezone during the first render would therefore emit different
 * text on the server and on the client and trip React's hydration
 * reconciliation.
 *
 * The chosen contract (assumption 5, approved) is:
 *   1. The initial render — on the server AND on the client before effects
 *      run — is a locale-independent, timezone-independent UTC rendering:
 *      `"2026-09-13 10:00 UTC"`. It is hand-built from `getUTC*` parts (not
 *      `Intl`, whose output depends on the runtime locale) so the server and
 *      the browser are byte-identical by construction.
 *   2. After hydration, React re-renders with the viewer's local rendering
 *      via `Intl.DateTimeFormat` with `timeZoneName: "short"` (e.g.
 *      "Sep 13, 2026, 06:00 AM EDT" in Toronto). The server snapshot never
 *      takes part in a client reconciliation mismatch, so React only ever
 *      reconciles the two identical UTC renders; the client update is an
 *      ordinary re-render.
 *
 * No `suppressHydrationWarning` is used and none is needed.
 *
 * ## Mechanism deviation from the approved plan (recorded, behaviour unchanged)
 *
 * Assumption 5 sketched step 2 as a `useEffect` writing state after mount.
 * That literal mechanism is rejected by this repo's enabled
 * `react-hooks/set-state-in-effect` rule (eslint-config-next v16 / React
 * Compiler lint), which forbids synchronous `setState` in an effect body as a
 * cascading-render hazard. The canonical React-18+ replacement for "render a
 * client-only value after hydration" is `useSyncExternalStore` with a
 * `getServerSnapshot` that returns the UTC fallback — it is what the React
 * docs recommend over the mounted-flag effect this rule is meant to catch.
 * The behaviour contract above is unchanged: server/no-JS and hydration render
 * the byte-identical UTC fallback, and the local rendering appears only after
 * hydration. The snapshot getters return strings, so their `Object.is`
 * comparison is value-based and cannot loop.
 *
 * ## Date-only mode (`format="date"`, P41b)
 *
 * The optional `format` prop selects a date-only label ("Date" surfaces
 * such as event date ranges). Server and hydration render the UTC date
 * `YYYY-MM-DD` (derived from `formatUtcDate(parseNaiveUtc(...))`, or the
 * raw string when unparsable); after hydration the client renders the local
 * `Intl.DateTimeFormat` date (`year numeric, month short, day numeric`).
 * The `<time dateTime>` attribute is still the UTC ISO instant, and the
 * same `useSyncExternalStore` mechanism is used, so no hydration warning
 * is needed. The default `"datetime"` mode keeps today's behaviour exactly.
 *
 * ## Naive-string interpretation
 *
 * A `Date` parsed from `"...T10:00:00"` (no offset) is treated as *local*
 * time by the ECMAScript spec, which would silently defeat the UTC
 * interpretation. The shared `parseNaiveUtc` helper (moved to `@/time` at
 * P16) therefore appends a UTC designator to offset-less inputs before
 * parsing, and only leaves strings that already carry `Z` or a `±HH:MM`
 * offset untouched. Date-only strings are handled too, for robustness, even
 * though the wire schema emits date-times.
 *
 * ## Why this component is a Client Component
 *
 * `useEffect` is a browser-only concern and Next.js requires a `"use client"`
 * boundary for it. The rest of the fixture-list tree stays server-rendered
 * (matching `page.tsx`'s existing Server Component pattern); only this leaf
 * needs the client runtime.
 */

import { useSyncExternalStore, type JSX } from "react";

import { formatUtcDate, parseNaiveUtc } from "@/time";

/** How `FixtureTimestamp` formats its visible text (P41b). */
export type FixtureTimestampFormat = "datetime" | "date";

/** Props of the fixture timestamp (see component doc). */
export interface FixtureTimestampProps {
  /**
   * The fixture's `scheduled_at` wire value: an ISO-8601 string, normally
   * without a timezone offset (interpreted as UTC; see top-of-file note).
   */
  scheduledAt: string;
  /**
   * Visible format: `"datetime"` (default) renders date and time with a
   * zone abbreviation after hydration; `"date"` renders a date-only label
   * (see the top-of-file date-only note).
   */
  format?: FixtureTimestampFormat;
}

/**
 * Options for the post-mount local rendering. `timeZoneName: "short"` is
 * required by decision G ("the zone abbreviation shown explicitly") and is
 * deliberately kept in one place so the test can build the expected string
 * from the same options object shape.
 */
const LOCAL_FORMAT_OPTIONS: Intl.DateTimeFormatOptions = {
  year: "numeric",
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  timeZoneName: "short",
};

/**
 * Options for the post-mount local rendering in date-only mode (P41b):
 * a local calendar date with abbreviated month and no time or zone.
 */
const LOCAL_DATE_FORMAT_OPTIONS: Intl.DateTimeFormatOptions = {
  year: "numeric",
  month: "short",
  day: "numeric",
};

/**
 * Renders the locale-independent UTC fallback label, e.g.
 * `"2026-09-13 10:00 UTC"`. Hand-built from `toISOString()` (an intrinsic
 * method that is independent of the runtime locale and timezone), so the
 * server and the pre-effect client renders are byte-identical.
 *
 * @param scheduledAt - The raw `scheduled_at` wire value.
 * @param format - `"datetime"` for `YYYY-MM-DD HH:MM UTC`; `"date"` for the
 *   UTC calendar date `YYYY-MM-DD`.
 * @returns The UTC fallback label, or the raw input unchanged when it
 *   cannot be parsed (never throws — a malformed timestamp must not crash
 *   a row).
 * @throws Nothing — `Date.prototype.toISOString` can throw `RangeError` for
 *   an invalid date, but that path is unreachable here because `parseNaiveUtc`
 *   has already rejected invalid inputs.
 */
export function formatUtcFallback(
  scheduledAt: string,
  format: FixtureTimestampFormat,
): string {
  const instant = parseNaiveUtc(scheduledAt);
  if (instant === null) {
    return scheduledAt;
  }
  if (format === "date") {
    return formatUtcDate(instant);
  }
  return `${instant.toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

/**
 * Renders the post-mount label in the viewer's local timezone with an
 * explicit zone abbreviation, e.g. `"Sep 13, 2026, 06:00 AM EDT"`.
 *
 * @param scheduledAt - The raw `scheduled_at` wire value.
 * @param format - `"datetime"` for date+time+zone; `"date"` for a local
 *   date-only label.
 * @returns The local-timezone label, or the UTC fallback when the input is
 *   unparseable or `Intl` refuses to format it.
 * @throws Nothing — `Intl.DateTimeFormat` can throw `RangeError` for a
 *   malformed locale/options combination; the construction here uses fixed,
 *   spec-valid options, and any such `RangeError` is caught and degrades to
 *   the UTC fallback rather than propagating into the row render.
 */
export function formatLocalLabel(
  scheduledAt: string,
  format: FixtureTimestampFormat,
): string {
  const instant = parseNaiveUtc(scheduledAt);
  if (instant === null) {
    return formatUtcFallback(scheduledAt, format);
  }
  const options =
    format === "date" ? LOCAL_DATE_FORMAT_OPTIONS : LOCAL_FORMAT_OPTIONS;
  try {
    return new Intl.DateTimeFormat(undefined, options).format(instant);
  } catch {
    return formatUtcFallback(scheduledAt, format);
  }
}

/**
 * The machine-readable `dateTime` attribute value: a UTC-normalised ISO-8601
 * string so the markup carries an unambiguous instant even while the visible
 * text is the UTC fallback.
 *
 * @param scheduledAt - The raw `scheduled_at` wire value.
 * @returns The normalised ISO string (`...Z`), or the raw input unchanged
 *   when it cannot be parsed.
 * @throws Nothing — see `formatUtcFallback` for the invalid-date note.
 */
function toUtcIsoString(scheduledAt: string): string {
  const instant = parseNaiveUtc(scheduledAt);
  return instant === null ? scheduledAt : instant.toISOString();
}

/**
 * No-op subscription for `useSyncExternalStore`. The client snapshot is a
 * pure function of the prop and the runtime timezone and there is no external
 * event to observe, so nothing is subscribed to; React only requires a stable
 * function identity that returns an unsubscribe callback. Defined at module
 * scope so its identity never changes between renders (which would force
 * pointless resubscription).
 *
 * @returns An unsubscribe callback that does nothing.
 * @throws Nothing.
 */
function subscribeToNothing(): () => void {
  return () => {};
}

/**
 * Renders a fixture's scheduled start under decision G: a stable UTC fallback
 * as the server / hydration snapshot, swapped for a local-timezone,
 * zone-abbreviated rendering once running on the client (see the top-of-file
 * contract, including the recorded `useSyncExternalStore` deviation).
 *
 * @param props.scheduledAt - The fixture's ISO-8601 `scheduled_at` value
 *   (normally without an offset; interpreted as UTC).
 * @param props.format - Visible format; `"datetime"` (default) renders
 *   date+time+zone after hydration, `"date"` renders a date-only label.
 * @returns A `<time>` element whose `dateTime` is the UTC-normalised ISO
 *   string and whose text is the UTC fallback on the server/hydration render
 *   and the viewer's local rendering on the client.
 * @throws Nothing — malformed timestamps and `Intl.DateTimeFormat`
 *   `RangeError`s are handled internally and degrade to the UTC fallback /
 *   raw string (see `formatUtcFallback` / `formatLocalLabel`).
 */
export function FixtureTimestamp({
  scheduledAt,
  format = "datetime",
}: FixtureTimestampProps): JSX.Element {
  // getServerSnapshot runs during SSR and hydration; getSnapshot runs on the
  // client (including after hydration), which is where the local timezone is
  // available. Both return strings, so React's value comparison is stable.
  const text = useSyncExternalStore(
    subscribeToNothing,
    () => formatLocalLabel(scheduledAt, format),
    () => formatUtcFallback(scheduledAt, format),
  );

  return <time dateTime={toUtcIsoString(scheduledAt)}>{text}</time>;
}
