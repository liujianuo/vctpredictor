"use client";

/*
 * DateRange.tsx — a date-only range label for event metadata (task 130 /
 * P41b, design decision D7).
 *
 * Purely presentational formatting: it never parses or does arithmetic on
 * dates itself. Two endpoints are treated as the same day when their
 * formatted date labels match, using the same UTC-server / local-client
 * rule as `FixtureTimestamp` (the UTC `YYYY-MM-DD` labels on the server and
 * during hydration, the local `Intl` date labels on the client). When both
 * endpoints are present and fall on different days, the two dates are
 * joined with an en dash surrounded by spaces; a single endpoint, equal
 * strings, or a same-day pair renders one date. The dates themselves are
 * formatted by `FixtureTimestamp` in `"date"` mode.
 */

import { useSyncExternalStore, type JSX } from "react";

import { FixtureTimestamp } from "@/components/fixtures";
import {
  formatLocalLabel,
  formatUtcFallback,
} from "@/components/fixtures/FixtureTimestamp";

/** Props of the event date range (see component doc). */
export interface DateRangeProps {
  /** The range's start wire timestamp, or `null` when unknown. */
  start: string | null;
  /** The range's end wire timestamp, or `null` when unknown. */
  end: string | null;
}

/**
 * No-op subscription for `useSyncExternalStore`. The same-day snapshot is a
 * pure function of the props and the runtime timezone, with no external
 * event to observe, so nothing is subscribed to. Defined at module scope so
 * its identity never changes between renders.
 *
 * @returns An unsubscribe callback that does nothing.
 * @throws Nothing.
 */
function subscribeToNothing(): () => void {
  return () => {};
}

/**
 * Renders a date-only range between two ISO-8601 wire timestamps.
 *
 * @param props.start - The start wire timestamp, or `null`.
 * @param props.end - The end wire timestamp, or `null`.
 * @returns `null` when both endpoints are `null`; one date-only
 *   `FixtureTimestamp` when exactly one endpoint is `null`, when the two
 *   strings are equal, or when their formatted date labels match (same
 *   calendar day under the active server/client formatting rule); otherwise
 *   two date-only timestamps joined by `" – "`.
 * @throws Nothing — both endpoints are passed to `FixtureTimestamp`, which
 *   degrades to the raw string for unparsable values.
 */
export function DateRange({ start, end }: DateRangeProps): JSX.Element | null {
  const sameDay = useSyncExternalStore(
    subscribeToNothing,
    () =>
      start !== null &&
      end !== null &&
      formatLocalLabel(start, "date") === formatLocalLabel(end, "date"),
    () =>
      start !== null &&
      end !== null &&
      formatUtcFallback(start, "date") === formatUtcFallback(end, "date"),
  );

  if (start === null) {
    return end === null ? null : (
      <FixtureTimestamp scheduledAt={end} format="date" />
    );
  }
  if (end === null || start === end || sameDay) {
    return <FixtureTimestamp scheduledAt={start} format="date" />;
  }
  return (
    <>
      <FixtureTimestamp scheduledAt={start} format="date" />
      {" – "}
      <FixtureTimestamp scheduledAt={end} format="date" />
    </>
  );
}
