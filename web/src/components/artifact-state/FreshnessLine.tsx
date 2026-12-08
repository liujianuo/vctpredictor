/*
 * FreshnessLine.tsx — the P25 always-visible freshness line (roadmap P25;
 * plan item 7).
 *
 * ## Why this exists (and why it is a Server Component)
 *
 * P16's stale banner is a client-only leaf: under `output: "export"` the
 * HTML is built once and served unchanged, so staleness must be judged
 * against the *viewer's* clock, which needs JavaScript. The consequence
 * documented there is that without JavaScript there is no staleness
 * signal at all. This component closes that gap: it renders the
 * artifact's `generated_at` as an always-visible line on the server, so
 * the line is in the static HTML and works with JavaScript disabled
 * (decision D4, completing §3's staleness corollary).
 *
 * It is deliberately static: no live-region role, no relative "N days
 * ago" (that needs the viewer's clock and is the banner's job). The date
 * is wrapped in a `<time>` element with a machine-readable `dateTime`
 * and formatted locale-independently via `formatUtcDateTime`.
 */

import type { JSX } from "react";

import { formatUtcDateTime, parseNaiveUtc } from "@/time";

/** Props of the freshness line (see component doc). */
export interface FreshnessLineProps {
  /**
   * The artifact's `generated_at` wire value (normally an offset-less
   * ISO string, read as UTC by `parseNaiveUtc`).
   */
  generatedAt: string;
}

/**
 * Renders the artifact's `generated_at` as an always-visible, static
 * freshness line (server-rendered, so it works without JavaScript).
 *
 * @param props.generatedAt - The artifact's `generated_at` wire value.
 * @returns A `<p data-freshness-line>` with the UTC date-time, or the
 *   unreadable-time fallback when the value cannot be parsed.
 * @throws Nothing — `parseNaiveUtc` returns null for bad input, and the
 *   component degrades to the raw-string fallback.
 */
export function FreshnessLine({
  generatedAt,
}: FreshnessLineProps): JSX.Element {
  const instant = parseNaiveUtc(generatedAt);

  if (instant === null) {
    return (
      <p data-freshness-line className="text-sm text-muted">
        Predictions generated at an unreadable time (&quot;{generatedAt}&quot;).
      </p>
    );
  }

  return (
    <p data-freshness-line className="text-sm text-muted">
      Predictions generated{" "}
      <time dateTime={instant.toISOString()}>
        {formatUtcDateTime(instant)}
      </time>{" "}
      UTC.
    </p>
  );
}
