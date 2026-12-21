/*
 * DateRange.tsx — a date-only range label for event metadata (task 130 /
 * P41b, design decision D7).
 *
 * Purely presentational: it compares the two wire strings for exact
 * equality only and never parses or does arithmetic on dates. When both
 * endpoints are present and differ, the two dates are joined with an en dash
 * surrounded by spaces; a single endpoint (or equal endpoints) renders one
 * date. The dates themselves are formatted by `FixtureTimestamp` in
 * `"date"` mode, so they follow the same UTC-server / local-client rule as
 * every other timestamp on the site.
 */

import type { JSX } from "react";

import { FixtureTimestamp } from "@/components/fixtures";

/** Props of the event date range (see component doc). */
export interface DateRangeProps {
  /** The range's start wire timestamp, or `null` when unknown. */
  start: string | null;
  /** The range's end wire timestamp, or `null` when unknown. */
  end: string | null;
}

/**
 * Renders a date-only range between two ISO-8601 wire timestamps.
 *
 * @param props.start - The start wire timestamp, or `null`.
 * @param props.end - The end wire timestamp, or `null`.
 * @returns `null` when both endpoints are `null`; one date-only
 *   `FixtureTimestamp` when exactly one endpoint is `null` or when the two
 *   strings are equal; otherwise two date-only timestamps joined by
 *   `" – "`.
 * @throws Nothing — both endpoints are passed to `FixtureTimestamp`, which
 *   degrades to the raw string for unparsable values.
 */
export function DateRange({ start, end }: DateRangeProps): JSX.Element | null {
  if (start === null && end === null) {
    return null;
  }
  if (start === null) {
    return <FixtureTimestamp scheduledAt={end!} format="date" />;
  }
  if (end === null || start === end) {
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
