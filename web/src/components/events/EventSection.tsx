/*
 * EventSection.tsx — one event block on the Events index page (task 130 /
 * P41b, design decision D5).
 *
 * Renders an `<h3>` event-name link to the event page, the shared
 * `EventMeta` line, and the event's fixtures in artifact order. The rows
 * carry `showEvent={false}` because the event name is already the heading.
 * A current event that only has results shows the muted "No fixtures listed
 * yet." line instead of an empty fixture list.
 */

import Link from "next/link";
import type { JSX } from "react";

import { FixtureList } from "@/components/fixtures";
import type { Artifact, EventSummary } from "@/data/loadArtifact";
import { fixturesForEvent } from "@/eventIndex";
import { eventHref } from "@/routes";

import { EventMeta } from "./EventMeta";

/** Props of one event block on the Events index (see component doc). */
export interface EventSectionProps {
  /** The validated artifact supplying the event's fixtures. */
  artifact: Artifact;
  /** The event summary to render. */
  event: EventSummary;
}

/**
 * Renders one event section for the Events index.
 *
 * @param props.artifact - The validated artifact whose fixtures are listed.
 * @param props.event - The event summary to render.
 * @returns A `<section aria-labelledby>` containing the `<h3>` event link,
 *   `EventMeta`, and either the event's `FixtureList` (`showEvent={false}`)
 *   or, when `n_fixtures === 0`, the muted "No fixtures listed yet."
 *   paragraph.
 * @throws Nothing — helpers preserve artifact order; `FixtureList` and
 *   `EventMeta` are pure presentation over the supplied records.
 */
export function EventSection({
  artifact,
  event,
}: EventSectionProps): JSX.Element {
  const headingId = `event-heading-${event.key}`;
  const fixtures = fixturesForEvent(artifact, event.key);
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-3">
      <h3 id={headingId} className="text-base font-semibold">
        <Link href={eventHref(event.key)} className="hover:underline">
          {event.name}
        </Link>
      </h3>
      <EventMeta event={event} />
      {event.n_fixtures === 0 ? (
        <p className="text-sm text-muted">No fixtures listed yet.</p>
      ) : (
        <FixtureList fixtures={fixtures} showEvent={false} />
      )}
    </section>
  );
}
