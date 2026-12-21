/*
 * app/events/page.tsx — the Events index route (P41b, design decision D5).
 *
 * Lists current events, then upcoming events, each as an event section with
 * its metadata and fixtures. A heading is omitted when its group is empty;
 * when neither group has an event the page shows the empty paragraph and a
 * link to Past events.
 *
 * `getArtifact()` is called uncaught (Q3: a bad artifact fails `next build`)
 * and `assertEventIndex` verifies every fixture/result event key resolves so
 * an event can never silently vanish from this index.
 */

import type { Metadata } from "next";
import Link from "next/link";
import type { JSX } from "react";

import { EventSection } from "@/components/events";
import { PageShell } from "@/components/site";
import { getArtifact } from "@/data/loadArtifact";
import type { Artifact, EventStatus, EventSummary } from "@/data/loadArtifact";
import { assertEventIndex, eventsWithStatus } from "@/eventIndex";
import { PAST_EVENTS_HREF } from "@/routes";

/** Page metadata for the Events index. */
export const metadata: Metadata = {
  title: "Events — VCT Predictor",
};

/**
 * Renders one status group (heading plus its event sections).
 *
 * @param props.heading - The group `<h2>` text ("Current" or "Upcoming").
 * @param props.headingId - The fixed heading id used by the section's
 *   `aria-labelledby`.
 * @param props.events - The group's events in artifact order.
 * @param props.artifact - The validated artifact supplying fixtures.
 * @returns A `<section>` with the `<h2>` and one `EventSection` per event.
 * @throws Nothing — helpers and child components are pure presentation.
 */
function EventGroup({
  heading,
  headingId,
  events,
  artifact,
}: {
  heading: string;
  headingId: string;
  events: EventSummary[];
  artifact: Artifact;
}): JSX.Element {
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-4">
      <h2 id={headingId} className="text-lg font-semibold">
        {heading}
      </h2>
      {events.map((event) => (
        <EventSection key={event.key} artifact={artifact} event={event} />
      ))}
    </section>
  );
}

/** Props of the synchronous Events body (see `EventsPageBody`). */
export interface EventsPageBodyProps {
  /** The validated artifact to render from. */
  artifact: Artifact;
}

/**
 * Renders the synchronous Events index body.
 *
 * @param props.artifact - The validated artifact.
 * @returns A `PageShell` with the Events tab current, the `<h1>`, the
 *   non-empty status groups in Current → Upcoming order, or the muted
 *   empty paragraph plus a Past events link when both groups are empty.
 * @throws Error — propagated from `assertEventIndex` when the artifact's
 *   event index is inconsistent (duplicate/dangling keys).
 */
export function EventsPageBody({
  artifact,
}: EventsPageBodyProps): JSX.Element {
  assertEventIndex(artifact);
  const statuses: Array<{ status: EventStatus; label: string }> = [
    { status: "current", label: "Current" },
    { status: "upcoming", label: "Upcoming" },
  ];
  const groups = statuses.map(({ status, label }) => ({
    status,
    label,
    events: eventsWithStatus(artifact, status),
  }));
  const hasEvents = groups.some((group) => group.events.length > 0);

  return (
    <PageShell active="events" generatedAt={artifact.generated_at}>
      <h1 className="text-2xl font-semibold">Events</h1>
      {hasEvents ? (
        groups
          .filter((group) => group.events.length > 0)
          .map((group) => (
            <EventGroup
              key={group.status}
              heading={group.label}
              headingId={`events-${group.status}`}
              events={group.events}
              artifact={artifact}
            />
          ))
      ) : (
        <>
          <p className="text-sm text-muted">No current or upcoming events.</p>
          <p className="text-sm">
            <Link href={PAST_EVENTS_HREF} className="hover:underline">
              Past events
            </Link>
          </p>
        </>
      )}
    </PageShell>
  );
}

/**
 * Renders the Events index page from the loaded artifact.
 *
 * @returns The `EventsPageBody` for the loaded artifact.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()`.
 * @throws Error — propagated from `assertEventIndex`.
 */
export default async function EventsPage() {
  const artifact = await getArtifact();
  return <EventsPageBody artifact={artifact} />;
}
