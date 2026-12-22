/*
 * app/events/[eventKey]/page.tsx — the per-event static detail route
 * (P41b, design decision D10).
 *
 * One route serves every event status so a completed event's URL does not
 * change if a later refresh changes its status. `generateStaticParams`
 * lists every event key in artifact order, `dynamicParams = false` forbids
 * any key not in that list, and the page calls `notFound()` for unknown
 * keys. Next 16's static export rejects an empty `generateStaticParams`, so
 * an empty events list falls back to the `_none` placeholder (same reason as
 * the match route; it cannot match the contract's event-key pattern).
 *
 * `getArtifact()` is called uncaught (Q3: a bad artifact fails `next build`)
 * and `assertEventIndex` verifies the event index in both
 * `generateStaticParams` and the page body.
 */

import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import type { JSX } from "react";

import { EventMeta } from "@/components/events";
import { FixtureList } from "@/components/fixtures";
import { ResultRowList } from "@/components/results";
import { PageShell } from "@/components/site";
import { getArtifact } from "@/data/loadArtifact";
import type { Artifact, EventSummary } from "@/data/loadArtifact";
import {
  assertEventIndex,
  findEvent,
  fixturesForEvent,
  navSectionForEvent,
  resultsForEvent,
} from "@/eventIndex";
import { PAST_FORECASTS_HREF } from "@/routes";

/**
 * When `false`, an event key missing from `generateStaticParams` resolves
 * to a 404 and is never rendered on demand — the static export ships
 * exactly the listed keys (plus the off-season placeholder, which
 * `notFound()`s).
 */
export const dynamicParams = false;

/**
 * The placeholder `eventKey` returned by `generateStaticParams` when the
 * artifact has no events, so the off-season build still emits a (notFound)
 * page rather than failing on an empty params list. It starts with an
 * underscore, which no contract event key ever does.
 */
export const PLACEHOLDER_EVENT_KEY = "_none";

/**
 * Lists the static params for the per-event route, in artifact order.
 *
 * @returns One `{ eventKey }` object per event in `artifact.events`, or a
 *   single `{ eventKey: PLACEHOLDER_EVENT_KEY }` when there are no events.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()`.
 * @throws Error — propagated from `assertEventIndex` when the artifact's
 *   event index is inconsistent.
 */
export async function generateStaticParams(): Promise<
  Array<{ eventKey: string }>
> {
  const artifact = await getArtifact();
  assertEventIndex(artifact);
  if (artifact.events.length === 0) {
    return [{ eventKey: PLACEHOLDER_EVENT_KEY }];
  }
  return artifact.events.map((event) => ({ eventKey: event.key }));
}

/**
 * Builds the page `<title>` from the matched event.
 *
 * @param params.params - The awaited route params (`eventKey`).
 * @returns `"{name} — VCT Predictor"` for a known key, or
 *   `"Event not found — VCT Predictor"` for an unknown key or the
 *   off-season placeholder.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()`.
 */
export async function generateMetadata({
  params,
}: {
  params: Promise<{ eventKey: string }>;
}): Promise<Metadata> {
  const { eventKey } = await params;
  const artifact = await getArtifact();
  const event = findEvent(artifact, eventKey);
  if (event === undefined) {
    return { title: "Event not found — VCT Predictor" };
  }
  return { title: `${event.name} — VCT Predictor` };
}

/** Props of the synchronous event page body (see `EventPageBody`). */
export interface EventPageBodyProps {
  /** The validated artifact supplying the event's fixtures and results. */
  artifact: Artifact;
  /** The matched event summary to display. */
  event: EventSummary;
  /** `artifact.generated_at` for the artifact-state notices. */
  generatedAt: string;
}

/**
 * The synchronous body of one event page: shell, `<h1>`, metadata line with
 * status, and the Fixtures / Results sections that have records or, for a
 * current event, a no-fixtures line.
 *
 * @param props.artifact - The validated artifact.
 * @param props.event - The matched event summary.
 * @param props.generatedAt - `artifact.generated_at`.
 * @returns A `PageShell` whose active tab is Events or Past events
 *   according to `navSectionForEvent(event)` (with `currentIs="section"`),
 *   the event name `<h1>`, `EventMeta` with the status word, a "Fixtures"
 *   section with `FixtureList showEvent={false}` when `n_fixtures > 0` (or
 *   the muted "No fixtures listed yet." line when the event is `current`
 *   with zero fixtures), and a "Results" section with the past-forecasts
 *   link and full `ResultRowList` when `n_results > 0`.
 * @throws Error — propagated from `assertEventIndex` when the artifact's
 *   event index is inconsistent.
 */
export function EventPageBody({
  artifact,
  event,
  generatedAt,
}: EventPageBodyProps): JSX.Element {
  assertEventIndex(artifact);
  const nav = navSectionForEvent(event);
  return (
    <PageShell
      active={nav}
      currentIs="section"
      generatedAt={generatedAt}
    >
      <h1 className="text-2xl font-semibold">{event.name}</h1>
      <EventMeta event={event} showStatus />
      {event.n_fixtures > 0 || event.status === "current" ? (
        <section aria-labelledby="event-fixtures" className="flex flex-col gap-3">
          <h2 id="event-fixtures" className="text-lg font-semibold">
            Fixtures
          </h2>
          {event.n_fixtures > 0 ? (
            <FixtureList
              fixtures={fixturesForEvent(artifact, event.key)}
              showEvent={false}
            />
          ) : (
            <p className="text-sm text-muted">No fixtures listed yet.</p>
          )}
        </section>
      ) : null}
      {event.n_results > 0 ? (
        <section aria-labelledby="event-results" className="flex flex-col gap-3">
          <h2 id="event-results" className="text-lg font-semibold">
            Results
          </h2>
          <p className="text-sm text-muted">
            <Link href={PAST_FORECASTS_HREF} className="hover:underline">
              How past forecasts were made
            </Link>
          </p>
          <ResultRowList results={resultsForEvent(artifact, event.key)} />
        </section>
      ) : null}
    </PageShell>
  );
}

/**
 * Renders one event's detail page.
 *
 * @param params.params - The awaited route params (`eventKey`).
 * @returns The `EventPageBody` for a known event key, or `notFound()` for
 *   any unknown key (including the off-season placeholder).
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()`.
 * @throws Error — propagated from `assertEventIndex`.
 */
export default async function EventPage({
  params,
}: {
  params: Promise<{ eventKey: string }>;
}) {
  const { eventKey } = await params;
  const artifact = await getArtifact();
  assertEventIndex(artifact);
  const event = findEvent(artifact, eventKey);
  if (event === undefined) {
    notFound();
  }
  return (
    <EventPageBody
      artifact={artifact}
      event={event}
      generatedAt={artifact.generated_at}
    />
  );
}
