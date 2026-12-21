/*
 * app/past/page.tsx — the Past events index route (P41b, decision D6).
 *
 * Lists completed events in artifact order (newest first), each previewing
 * its newest five results and linking to its event page. Current-event
 * results are excluded here: they live on their event page and are counted
 * on the Events tab.
 *
 * `getArtifact()` is called uncaught (Q3) and `assertEventIndex` verifies
 * every fixture/result event key resolves.
 */

import type { Metadata } from "next";
import Link from "next/link";
import type { JSX } from "react";

import { PastEventSection } from "@/components/events";
import { PageShell } from "@/components/site";
import { getArtifact } from "@/data/loadArtifact";
import type { Artifact } from "@/data/loadArtifact";
import { assertEventIndex, eventsWithStatus } from "@/eventIndex";
import { PAST_FORECASTS_HREF } from "@/routes";

/** Page metadata for the Past events index. */
export const metadata: Metadata = {
  title: "Past events — VCT Predictor",
};

/** Props of the synchronous Past events body (see `PastPageBody`). */
export interface PastPageBodyProps {
  /** The validated artifact to render from. */
  artifact: Artifact;
}

/**
 * Renders the synchronous Past events index body.
 *
 * @param props.artifact - The validated artifact.
 * @returns A `PageShell` with the Past events tab current, the `<h1>`, the
 *   P34 intro copy and past-forecasts link, one `PastEventSection` per
 *   completed event in artifact order, or "No past events yet." when there
 *   are none.
 * @throws Error — propagated from `assertEventIndex` when the artifact's
 *   event index is inconsistent (duplicate/dangling keys).
 */
export function PastPageBody({ artifact }: PastPageBodyProps): JSX.Element {
  assertEventIndex(artifact);
  const completed = eventsWithStatus(artifact, "completed");
  return (
    <PageShell active="past" generatedAt={artifact.generated_at}>
      <h1 className="text-2xl font-semibold">Past events</h1>
      <p className="text-sm text-muted">
        Finished matches, each shown with the forecast the model made before
        it was played.
      </p>
      <p className="text-sm text-muted">
        <Link href={PAST_FORECASTS_HREF} className="hover:underline">
          How past forecasts were made
        </Link>
      </p>
      {completed.length === 0 ? (
        <p className="text-sm text-muted">No past events yet.</p>
      ) : (
        completed.map((event) => (
          <PastEventSection key={event.key} artifact={artifact} event={event} />
        ))
      )}
    </PageShell>
  );
}

/**
 * Renders the Past events index page from the loaded artifact.
 *
 * @returns The `PastPageBody` for the loaded artifact.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()`.
 * @throws Error — propagated from `assertEventIndex`.
 */
export default async function PastPage() {
  const artifact = await getArtifact();
  return <PastPageBody artifact={artifact} />;
}
