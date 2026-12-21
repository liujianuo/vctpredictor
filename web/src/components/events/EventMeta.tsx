/*
 * EventMeta.tsx — the muted one-line metadata for an event (task 130 /
 * P41b, design decisions D5/D6/D10).
 *
 * Parts are joined with `" · "` and omitted when absent: region label when
 * non-null, the date-only range, the fixture count only when it is greater
 * than zero, and the result count only when it is greater than zero. The
 * per-event page also opts into a leading status word ("Current", "Upcoming"
 * or "Completed").
 */

import type { JSX, ReactNode } from "react";

import { countLabel, regionLabel } from "@/eventIndex";
import type { EventStatus, EventSummary } from "@/data/loadArtifact";

import { DateRange } from "./DateRange";

/** Props of the event metadata line (see component doc). */
export interface EventMetaProps {
  /** The event summary whose fields are rendered. */
  event: EventSummary;
  /**
   * When true, prepend the event's status word ("Current", "Upcoming" or
   * "Completed") to the line. Default false (index sections already have a
   * status heading above them).
   */
  showStatus?: boolean;
}

/**
 * Maps an event status to its display word.
 *
 * @param status - The contract status value.
 * @returns `"Current"`, `"Upcoming"` or `"Completed"`.
 * @throws Error — when a status outside the contract vocabulary is passed.
 */
function statusWord(status: EventStatus): string {
  switch (status) {
    case "current":
      return "Current";
    case "upcoming":
      return "Upcoming";
    case "completed":
      return "Completed";
    default: {
      const unexpected: never = status;
      throw new Error(`EventMeta: unexpected status ${String(unexpected)}`);
    }
  }
}

/**
 * Renders an event's muted metadata line.
 *
 * @param props.event - The event summary to describe.
 * @param props.showStatus - Whether to prepend the status word (default
 *   false).
 * @returns A `<p>` of the present parts joined by `" · "`: optional status,
 *   optional region label, optional date range, fixture count only when
 *   `n_fixtures > 0`, and result count only when `n_results > 0`.
 * @throws Error — propagated from `regionLabel` for an unknown region or
 *   from `statusWord` (via this component's own mapping) for an unknown
 *   status.
 */
export function EventMeta({
  event,
  showStatus = false,
}: EventMetaProps): JSX.Element {
  const parts: ReactNode[] = [];
  if (showStatus) {
    parts.push(statusWord(event.status));
  }
  const region = regionLabel(event.region);
  if (region !== null) {
    parts.push(region);
  }
  if (event.first_match_at !== null || event.last_match_at !== null) {
    parts.push(
      <DateRange start={event.first_match_at} end={event.last_match_at} />,
    );
  }
  if (event.n_fixtures > 0) {
    parts.push(countLabel(event.n_fixtures, "fixture", "fixtures"));
  }
  if (event.n_results > 0) {
    parts.push(countLabel(event.n_results, "result", "results"));
  }
  return (
    <p className="text-sm text-muted">
      {parts.map((part, index) => (
        <span key={index}>
          {index > 0 ? " · " : null}
          {part}
        </span>
      ))}
    </p>
  );
}
