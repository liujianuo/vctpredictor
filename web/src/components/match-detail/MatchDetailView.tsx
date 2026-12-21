/*
 * MatchDetailView.tsx — the P15 composition of the Tier A/B/C panels into
 * one match view (roadmap P15; presentation_layer.md §7.2 and §8).
 *
 * DOM order (P19's Bo5 caveat first, then §7.2's A → B → C):
 *   Bo5Caveat (flagged fixtures only) → OverallResultPanel (Tier A, with
 *   the P20 narrative line above its panels when non-empty) →
 *   ReconciliationNote → MapLeveragePanel (Tier B) → RankedVetoPanel
 *   (Tier C).
 *
 * ## Reconciliation note placement (decision 5)
 *
 * The note renders ONCE, directly beneath Tier A and before Tier B. The
 * mismatch it explains exists between the headline (Tier A) and both
 * top-N tables (B and C), so it sits where a reader first moves from one to
 * the other. It is not repeated per tier — the per-tier coverage lines
 * already carry constraint 1.
 *
 * ## Section landmarks and heading hierarchy (decision 6)
 *
 * Each tier is wrapped in a `<section>`. By default (`headings` false) the
 * sections carry `aria-label` with labels "Overall result", "Map leverage"
 * and "Likely vetos", so landmarks exist without committing to heading
 * levels. When `headings` is true (the match detail page opts in), the
 * sections switch to `aria-labelledby` pointing at one `<h2>` per tier, so
 * the visible heading doubles as the accessible label and there is no
 * duplicate label. The `<h1>`/team header still belongs to the page
 * (`app/match/[matchId]/page.tsx`), never this view.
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

import { TEAM_SCOPE_CLASS, teamScopeStyle } from "@/components/team";
import type { Fixture } from "@/data/loadArtifact";

import { Bo5Caveat } from "./Bo5Caveat";
import {
  MapLeveragePanel,
  SECTION_LABEL as MAP_LEVERAGE_LABEL,
} from "./MapLeveragePanel";
import { OverallResultPanel } from "./OverallResultPanel";
import {
  RankedVetoPanel,
  RANKED_VETO_LABEL as VETOS_LABEL,
} from "./RankedVetoPanel";
import { ReconciliationNote } from "./ReconciliationNote";

/** Visible Tier A label, rendered as an `<h2>` only when `headings` is on. */
const OVERALL_RESULT_LABEL = "Overall result";

/**
 * Fixed `id`s for the three tier headings, used only when `headings` is on.
 * They are fixed (not `useId()`) because the match detail page renders at
 * most one `MatchDetailView` per page; the ids are unique per view by
 * construction and stable across server/client render for the static
 * export.
 */
const OVERALL_HEADING_ID = "match-overall-result";
const LEVERAGE_HEADING_ID = "match-map-leverage";
const VETOS_HEADING_ID = "match-likely-vetos";

/** Props of the composed match view (see component doc). */
export interface MatchDetailViewProps {
  /**
   * The fixture to render: one entry of `Artifact.fixtures`. Each tier
   * reads its own narrow slice of it; `Bo5Caveat` reads
   * `bo5_unvalidated`; nothing here re-derives from the probabilities.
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
  /**
   * When `true`, render one visible `<h2>` per tier and switch each
   * `<section>` from `aria-label` to `aria-labelledby` (pointing at its
   * heading). Defaults to `false`, which preserves the flat P15 layout and
   * the existing tests unchanged. The match detail page passes `true`.
   */
  headings?: boolean;
}

/**
 * Renders the composed match view for one fixture (see the top-of-file
 * notes for order, note placement, landmark and no-recompute decisions).
 *
 * @param props.fixture - The fixture whose prediction is displayed.
 * @param props.intervalsPresent - `artifact.intervals_present` for the
 *   artifact this fixture came from.
 * @param props.sampleCount - `artifact.knobs.n_samples` for the note.
 * @param props.headings - When `true`, render one `<h2>` per tier and use
 *   `aria-labelledby` instead of `aria-label` (default `false`).
 * @returns A `<div>` stacking the P19 `Bo5Caveat` (only for a flagged
 *   fixture) before the three `<section>` tiers in A → B → C order, with
 *   exactly one `ReconciliationNote` between Tier A and Tier B. Without
 *   `headings` the sections use `aria-label`; with `headings` they use
 *   `aria-labelledby` pointing at an `<h2>` per tier. No page `<h1>`, team
 *   header or route chrome is rendered.
 * @throws Error — propagated from any tier panel when the fixture's
 *   vectors are malformed or a veto step is missing a team (those are
 *   "payload and view disagree" failures that must not render silently
 *   wrong).
 */
export function MatchDetailView({
  fixture,
  intervalsPresent,
  sampleCount,
  headings = false,
}: MatchDetailViewProps): JSX.Element {
  // One tree serves both modes: the section landmark either points at a
  // visible heading (headings on) or carries the label itself (default),
  // and the B/C panels render their own label as <h2> only when headings
  // is on. This keeps the A → note → B → C composition in a single place.
  const overallSectionProps = headings
    ? { "aria-labelledby": OVERALL_HEADING_ID }
    : { "aria-label": OVERALL_RESULT_LABEL };
  const leverageSectionProps = headings
    ? { "aria-labelledby": LEVERAGE_HEADING_ID }
    : { "aria-label": MAP_LEVERAGE_LABEL };
  const vetosSectionProps = headings
    ? { "aria-labelledby": VETOS_HEADING_ID }
    : { "aria-label": VETOS_LABEL };

  return (
    <div
      className={`${TEAM_SCOPE_CLASS} flex flex-col gap-8`}
      style={teamScopeStyle(fixture.team_a, fixture.team_b)}
    >
      <Bo5Caveat unvalidated={fixture.bo5_unvalidated} />
      <section {...overallSectionProps}>
        {headings ? (
          <h2 id={OVERALL_HEADING_ID} className="text-base font-medium">
            {OVERALL_RESULT_LABEL}
          </h2>
        ) : null}
        {fixture.narrative !== "" ? (
          <p data-narrative className="max-w-prose text-base">
            {fixture.narrative}
          </p>
        ) : null}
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
      <section {...leverageSectionProps}>
        <MapLeveragePanel
          fixture={fixture}
          labelAs={headings ? "h2" : undefined}
          labelId={headings ? LEVERAGE_HEADING_ID : undefined}
        />
      </section>
      <section {...vetosSectionProps}>
        <RankedVetoPanel
          fixture={fixture}
          labelAs={headings ? "h2" : undefined}
          labelId={headings ? VETOS_HEADING_ID : undefined}
        />
      </section>
    </div>
  );
}
