/*
 * EventList.tsx — compact event rows for the Events and Past events index
 * pages (P45, design decision B-D1).
 *
 * Renders a `<ul>` of hairline-separated `<li>` rows in artifact order.
 * Each row has an event-name link as the heading (at the requested level)
 * with the shared `EventMeta` line below it. Only the event name is a
 * link, so there is one link per row and no fixture or result rows here.
 */

import Link from "next/link";
import type { JSX } from "react";

import type { EventSummary } from "@/data/loadArtifact";
import { eventHref } from "@/routes";

import { EventMeta } from "./EventMeta";

/** Props of the compact event list (see component doc). */
export interface EventListProps {
  /** The events to render, in artifact order. */
  events: EventSummary[];
  /**
   * The heading element used for each event name: `"h3"` under a group
   * heading on Events, `"h2"` directly under the page heading on Past
   * events.
   */
  headingLevel: "h2" | "h3";
}

/**
 * Renders a compact list of event rows.
 *
 * @param props.events - The events to render, in the given order.
 * @param props.headingLevel - The heading element for each event name
 *   (`"h2"` or `"h3"`).
 * @returns A `<ul>` with one `<li>` per event, each holding the heading
 *   with an `eventHref(event.key)` link and the `EventMeta` line; or `null`
 *   when `events` is empty.
 * @throws Nothing — `EventMeta` is pure presentation over the supplied
 *   records and the link builder only percent-encodes the key.
 */
export function EventList({
  events,
  headingLevel,
}: EventListProps): JSX.Element | null {
  if (events.length === 0) {
    return null;
  }
  const Heading = headingLevel;
  return (
    <ul className="flex flex-col">
      {events.map((event) => (
        <li
          key={event.key}
          className="flex flex-col gap-1 border-b border-border py-4"
        >
          <Heading className="text-base font-semibold">
            <Link href={eventHref(event.key)} className="hover:underline">
              {event.name}
            </Link>
          </Heading>
          <EventMeta event={event} />
        </li>
      ))}
    </ul>
  );
}
