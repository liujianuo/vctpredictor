/*
 * app/events/page.tsx — the Events index route (P41b/P45, D5/B-D2).
 *
 * Lists current events, then upcoming events as compact event rows (name
 * link plus metadata). A heading is omitted when its group is empty; when
 * neither group has an event the page shows the empty paragraph and a link
 * to Past events.
 *
 * `getArtifact()` is called uncaught (Q3: a bad artifact fails `next build`)
 * and `assertEventIndex` verifies every fixture/result event key resolves so
 * an event can never silently vanish from this index.
 */

import type { Metadata } from "next";
import Link from "next/link";
import type { JSX } from "react";

import { EventList } from "@/components/events";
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
 * Renders one status group (heading plus its compact event list).
 *
 * @param props.heading - The group `<h2>` text ("Current" or "Upcoming").
 * @param props.headingId - The fixed heading id used by the section's
 *   `aria-labelledby`.
 * @param props.events - The group's events in artifact order.
 * @returns A `<section>` with the `<h2>` and an `EventList` at `h3`.
 * @throws Nothing — helpers and child components are pure presentation.
 */
function EventGroup({
  heading,
  headingId,
  events,
}: {
  heading: string;
  headingId: string;
  events: EventSummary[];
}): JSX.Element {
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-4">
      <h2 id={headingId} className="text-lg font-semibold">
        {heading}
      </h2>
      <EventList events={events} headingLevel="h3" />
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
 *   intro line when there are events, the non-empty status groups in
 *   Current → Upcoming order, or the muted empty paragraph plus a Past
 *   events link when both groups are empty.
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
        <>
          <p className="text-sm text-muted">
            Open an event to see the forecast for each of its matches.
          </p>
          {groups
            .filter((group) => group.events.length > 0)
            .map((group) => (
              <EventGroup
                key={group.status}
                heading={group.label}
                headingId={`events-${group.status}`}
                events={group.events}
              />
            ))}
        </>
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
