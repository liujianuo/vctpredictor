/*
 * MatchDetailView.tsx — the P15 composition of the Tier A/B/C panels into
 * one match view (roadmap P15; presentation_layer.md §7.2 and §8).
 *
 * DOM order (§7.2's A → B → C):
 *   OverallResultPanel (Tier A) → ReconciliationNote → MapLeveragePanel
 *   (Tier B) → RankedVetoPanel (Tier C).
 *
 * ## Reconciliation note placement (decision 5)
 *
 * The note renders ONCE, directly beneath Tier A and before Tier B. The
 * mismatch it explains exists between the headline (Tier A) and both
 * top-N tables (B and C), so it sits where a reader first moves from one to
 * the other. It is not repeated per tier — the per-tier coverage lines
 * already carry constraint 1.
 *
 * ## Section landmarks without a heading hierarchy (decision 6)
 *
 * Each tier is wrapped in a `<section aria-label=…>` with labels "Overall
 * result", "Map leverage" and "Likely vetos", so landmarks exist without
 * committing to heading levels. No page owns the match-detail heading
 * hierarchy yet (P15 wires no route), so no `<h1>`/`<h2>` and no team
 * header are rendered here — the future route owns those.
 *
 * ## Scalar props, not the artifact (decision 6)
 *
 * The view takes `fixture`, `intervalsPresent` and `sampleCount`. The
 * caller passes `artifact.intervals_present` and
 * `artifact.knobs.n_samples`, never the whole artifact — the same
 * narrow-prop pattern as `OverallResultPanel` (which takes
 * `intervalsPresent` itself).
 *
 * ## Never recompute (decision 7)
 *
 * No element here sums, averages or reweights `veto_probability` or
 * `p_a_wins_series`. The coverage-weighted diagnostic is export-side only
 * (§8: "Log it; do not display it"); the reconciliation note states the
 * mismatch qualitatively, with no derived number.
 */

import type { JSX } from "react";

import type { Fixture } from "@/data/loadArtifact";

import { MapLeveragePanel } from "./MapLeveragePanel";
import { OverallResultPanel } from "./OverallResultPanel";
import { RankedVetoPanel } from "./RankedVetoPanel";
import { ReconciliationNote } from "./ReconciliationNote";

/** Props of the composed match view (see component doc). */
export interface MatchDetailViewProps {
  /**
   * The fixture to render: one entry of `Artifact.fixtures`. Each tier
   * reads its own narrow slice of it; nothing here re-derives from the
   * probabilities.
   */
  fixture: Fixture;
  /**
   * `artifact.intervals_present`, passed straight to Tier A so it can
   * state explicitly when interval estimates are missing (assumption 3 of
   * P12: never re-derived on the frontend).
   */
  intervalsPresent: boolean;
  /**
   * `artifact.knobs.n_samples`: the sample count the reconciliation note
   * names for the headline. Passed by the caller, not read from the
   * fixture (it lives on `Artifact.knobs`, not `Fixture`).
   */
  sampleCount: number;
}

/**
 * Renders the composed match view for one fixture (see the top-of-file
 * notes for order, note placement, landmark and no-recompute decisions).
 *
 * @param props.fixture - The fixture whose prediction is displayed.
 * @param props.intervalsPresent - `artifact.intervals_present` for the
 *   artifact this fixture came from.
 * @param props.sampleCount - `artifact.knobs.n_samples` for the note.
 * @returns A `<div>` stacking the three `<section aria-label=…>` tiers in
 *   A → B → C order, with exactly one `ReconciliationNote` between Tier A
 *   and Tier B. No page `<h1>`, team header or route chrome is rendered.
 * @throws Error — propagated from any tier panel when the fixture's
 *   vectors are malformed or a veto step is missing a team (those are
 *   "payload and view disagree" failures that must not render silently
 *   wrong).
 */
export function MatchDetailView({
  fixture,
  intervalsPresent,
  sampleCount,
}: MatchDetailViewProps): JSX.Element {
  return (
    <div className="flex flex-col gap-8">
      <section aria-label="Overall result">
        <OverallResultPanel
          fixture={fixture}
          intervalsPresent={intervalsPresent}
        />
      </section>
      <ReconciliationNote
        topVetoCount={fixture.top_vetos.length}
        coverageMass={fixture.coverage_mass}
        sampleCount={sampleCount}
      />
      <section aria-label="Map leverage">
        <MapLeveragePanel fixture={fixture} />
      </section>
      <section aria-label="Likely vetos">
        <RankedVetoPanel fixture={fixture} />
      </section>
    </div>
  );
}
