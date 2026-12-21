/*
 * PastEventSection.tsx — one completed event block on the Past events page
 * (task 130 / P41b, design decision D6).
 *
 * Renders the event link as an `<h2>`, the shared `EventMeta` line (with
 * its result count), a preview of the newest five results as flat
 * `ResultRowList` rows, and an "All N results" link to the event page when
 * the event has more than five results.
 */

import Link from "next/link";
import type { JSX } from "react";

import { ResultRowList } from "@/components/results";
import type { Artifact, EventSummary } from "@/data/loadArtifact";
import { resultsForEvent } from "@/eventIndex";
import { eventHref } from "@/routes";

import { EventMeta } from "./EventMeta";

/** How many results a Past events section previews before linking out. */
export const PAST_EVENT_PREVIEW = 5;

/** Props of one completed event block on the Past events page. */
export interface PastEventSectionProps {
  /** The validated artifact supplying the event's results. */
  artifact: Artifact;
  /** The completed event summary to render. */
  event: EventSummary;
}

/**
 * Renders one completed event section for the Past events index.
 *
 * @param props.artifact - The validated artifact whose results are listed.
 * @param props.event - The completed event summary to render.
 * @returns A `<section aria-labelledby>` containing the `<h2>` event link,
 *   `EventMeta`, a flat `ResultRowList` of the first `PAST_EVENT_PREVIEW`
 *   results in artifact order, and, when `n_results > PAST_EVENT_PREVIEW`,
 *   an `All N results` link to the event page.
 * @throws Nothing — helpers preserve artifact order; `ResultRowList` and
 *   `EventMeta` are pure presentation over the supplied records.
 */
export function PastEventSection({
  artifact,
  event,
}: PastEventSectionProps): JSX.Element {
  const headingId = `past-event-heading-${event.key}`;
  const results = resultsForEvent(artifact, event.key);
  const preview = results.slice(0, PAST_EVENT_PREVIEW);
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-3">
      <h2 id={headingId} className="text-lg font-semibold">
        <Link href={eventHref(event.key)} className="hover:underline">
          {event.name}
        </Link>
      </h2>
      <EventMeta event={event} />
      <ResultRowList results={preview} />
      {event.n_results > PAST_EVENT_PREVIEW ? (
        <p className="text-sm">
          <Link href={eventHref(event.key)} className="hover:underline">
            All {event.n_results} results
          </Link>
        </p>
      ) : null}
    </section>
  );
}
