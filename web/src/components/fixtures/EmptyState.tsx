/*
 * EmptyState.tsx — the off-season empty state for the P11 fixture list
 * (roadmap P11; presentation_layer.md §7.1: "Empty state (no upcoming
 * fixtures — the off-season case) will occur regularly and needs designed
 * copy, not a blank page.").
 *
 * The copy is deliberately designed rather than a generic "no data" string:
 * it names the real state (the artifact schedules no upcoming matches),
 * explains why it is expected (between competitive stages), and says when it
 * will change (after the next export run). Register follows tokens.md's
 * statistical-reporting tone — informative and calm, no exclamation points,
 * no apologetic filler.
 *
 * This component is internal to `components/fixtures/` and is not exported
 * from the barrel; `FixtureList` is its only consumer.
 */

import type { JSX } from "react";

/**
 * Renders the designed off-season empty state.
 *
 * @returns A `<section>` with an `<h3>` heading and one explanatory
 *   paragraph. Rendered by `FixtureList` when the artifact's `fixtures`
 *   array is empty; the heading level sits below the page `<h1>` and the
 *   "Upcoming fixtures" `<h2>`.
 * @throws Nothing — static markup with no inputs.
 */
export function EmptyState(): JSX.Element {
  return (
    <section className="flex flex-col gap-2 border border-border bg-surface-raised p-6">
      <h3 className="text-lg font-medium">No upcoming fixtures</h3>
      <p className="max-w-prose text-sm text-muted">
        The current artifact schedules no upcoming matches. This is the normal
        state between competitive stages — the next batch of fixtures appears
        here once the export runs again.
      </p>
    </section>
  );
}
