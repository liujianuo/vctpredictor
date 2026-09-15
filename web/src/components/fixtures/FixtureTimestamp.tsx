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
 * ## Naive-string interpretation
 *
 * A `Date` parsed from `"...T10:00:00"` (no offset) is treated as *local*
 * time by the ECMAScript spec, which would silently defeat the UTC
 * interpretation. `parseScheduledAt` therefore appends a UTC designator to
 * offset-less inputs before parsing, and only leaves strings that already
 * carry `Z` or a `±HH:MM` offset untouched. Date-only strings are handled
 * too, for robustness, even though the wire schema emits date-times.
 *
 * ## Why this component is a Client Component
 *
 * `useEffect` is a browser-only concern and Next.js requires a `"use client"`
 * boundary for it. The rest of the fixture-list tree stays server-rendered
 * (matching `page.tsx`'s existing Server Component pattern); only this leaf
 * needs the client runtime.
 */

import { useSyncExternalStore, type JSX } from "react";

/** Props of the fixture timestamp (see component doc). */
export interface FixtureTimestampProps {
  /**
   * The fixture's `scheduled_at` wire value: an ISO-8601 string, normally
   * without a timezone offset (interpreted as UTC; see top-of-file note).
   */
  scheduledAt: string;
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
 * Parses `scheduled_at` into an instant, interpreting offset-less strings as
 * UTC rather than the browser's local time (see top-of-file note).
 *
 * @param scheduledAt - The raw `scheduled_at` wire value (may be malformed).
 * @returns The parsed `Date`, or null when no candidate form parses to a
 *   valid instant (including the empty string).
 * @throws Nothing — invalid input yields null rather than an exception; the
 *   component then degrades to showing the raw string.
 */
function parseScheduledAt(scheduledAt: string): Date | null {
  const trimmed = scheduledAt.trim();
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
 * Renders the locale-independent UTC fallback label, e.g.
 * `"2026-09-13 10:00 UTC"`. Hand-built from `toISOString()` (an intrinsic
 * method that is independent of the runtime locale and timezone), so the
 * server and the pre-effect client renders are byte-identical.
 *
 * @param scheduledAt - The raw `scheduled_at` wire value.
 * @returns The `YYYY-MM-DD HH:MM UTC` label, or the raw input unchanged when
 *   it cannot be parsed (never throws — a malformed timestamp must not crash
 *   a row).
 * @throws Nothing — `Date.prototype.toISOString` can throw `RangeError` for
 *   an invalid date, but that path is unreachable here because `parseScheduledAt`
 *   has already rejected invalid inputs.
 */
function formatUtcFallback(scheduledAt: string): string {
  const instant = parseScheduledAt(scheduledAt);
  if (instant === null) {
    return scheduledAt;
  }
  return `${instant.toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

/**
 * Renders the post-mount label in the viewer's local timezone with an
 * explicit zone abbreviation, e.g. `"Sep 13, 2026, 06:00 AM EDT"`.
 *
 * @param scheduledAt - The raw `scheduled_at` wire value.
 * @returns The local-timezone label, or the UTC fallback when the input is
 *   unparseable or `Intl` refuses to format it.
 * @throws Nothing — `Intl.DateTimeFormat` can throw `RangeError` for a
 *   malformed locale/options combination; the construction here uses fixed,
 *   spec-valid options, and any such `RangeError` is caught and degrades to
 *   the UTC fallback rather than propagating into the row render.
 */
function formatLocalLabel(scheduledAt: string): string {
  const instant = parseScheduledAt(scheduledAt);
  if (instant === null) {
    return formatUtcFallback(scheduledAt);
  }
  try {
    return new Intl.DateTimeFormat(undefined, LOCAL_FORMAT_OPTIONS).format(
      instant,
    );
  } catch {
    return formatUtcFallback(scheduledAt);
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
  const instant = parseScheduledAt(scheduledAt);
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
 * @returns A `<time>` element whose `dateTime` is the UTC-normalised ISO
 *   string and whose text is the UTC fallback on the server/hydration render
 *   and the viewer's local rendering on the client.
 * @throws Nothing — malformed timestamps and `Intl.DateTimeFormat`
 *   `RangeError`s are handled internally and degrade to the UTC fallback /
 *   raw string (see `formatUtcFallback` / `formatLocalLabel`).
 */
export function FixtureTimestamp({
  scheduledAt,
}: FixtureTimestampProps): JSX.Element {
  // getServerSnapshot runs during SSR and hydration; getSnapshot runs on the
  // client (including after hydration), which is where the local timezone is
  // available. Both return strings, so React's value comparison is stable.
  const text = useSyncExternalStore(
    subscribeToNothing,
    () => formatLocalLabel(scheduledAt),
    () => formatUtcFallback(scheduledAt),
  );

  return <time dateTime={toUtcIsoString(scheduledAt)}>{text}</time>;
}
