/*
 * ArchitectureSection.tsx — the "How it works" section of the
 * methodology page (P21b, §7.3; P38 cross-region copy).
 */

import type { JSX } from "react";

/** The fixed `id` the section's `aria-labelledby` points at. */
export const ARCHITECTURE_HEADING_ID = "methodology-how-it-works";

/**
 * Renders the two-stage architecture and all-region explanation.
 *
 * @returns A `<section aria-labelledby>` with an `<h2>` and three prose
 *   paragraphs describing the per-map model, the series simulation and
 *   the all-region training and league-strength inputs.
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
      <p className="text-sm text-muted">
        The model is trained on matches from all four VCT leagues — Americas,
        EMEA, Pacific and China — and the international events. Teams from
        different leagues rarely meet, so the model also estimates a strength
        for each league, overall and for the current season, from the matches
        where teams from different leagues do meet. The difference between the
        two teams&apos; league strengths is one of its inputs; for two teams
        from the same league it is zero.
      </p>
    </section>
  );
}
