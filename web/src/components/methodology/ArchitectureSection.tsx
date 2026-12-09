/*
 * ArchitectureSection.tsx — the "How it works" section of the
 * methodology page (P21b, §7.3).
 */

import type { JSX } from "react";

/** The fixed `id` the section's `aria-labelledby` points at. */
export const ARCHITECTURE_HEADING_ID = "methodology-how-it-works";

/**
 * Renders the two-stage architecture explanation.
 *
 * @returns A `<section aria-labelledby>` with an `<h2>` and two prose
 *   paragraphs describing the per-map model and the series simulation.
 * @throws Nothing — pure static copy.
 */
export function ArchitectureSection(): JSX.Element {
  return (
    <section aria-labelledby={ARCHITECTURE_HEADING_ID}>
      <h2 id={ARCHITECTURE_HEADING_ID} className="text-lg font-semibold">
        How it works
      </h2>
      <p className="text-sm text-muted">
        The prediction has two stages. A per-map model estimates, for each
        map, the four-way chance of either team winning in regulation or
        overtime. A series simulation then plays out the veto — the bans,
        picks and the forced decider — over the sampled sequences, and
        combines those per-map estimates into a series win probability.
      </p>
      <p className="text-sm text-muted">
        The ranked veto list on a match page is different: it shows the
        exact, individually-calculated outcome for each of the most likely
        veto sequences, ranked by how likely that exact sequence is.
      </p>
    </section>
  );
}
