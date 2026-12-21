/*
 * RankedVetoPanel.tsx — the P15 Tier C section container (roadmap P15;
 * presentation_layer.md §7.2 Tier C, §8).
 *
 * Wraps the existing P13a/P13b `RankedVetoList` in a section that carries
 * the Tier C label and the SHARED coverage sentence (decision 2). The list
 * itself is untouched — its props, keyboard mechanic, disclosure wiring and
 * tests are all unchanged; this container only adds the label and the
 * coverage line above it.
 *
 * ## §8 constraint 2: nothing after the list
 *
 * The panel renders, in order: the `RANKED_VETO_LABEL` element (a `<p>` by
 * default, an `<h2>` when the page opts in via `labelAs="h2"`), the
 * `coverageSentence` paragraph, and `RankedVetoList`. The list's `<ol>` is
 * the panel's LAST element child and nothing is rendered after it — no
 * footer, total row or "sums to" affordance that would invite adding the
 * ranked probabilities up (decision 3). That property is pinned by tests.
 *
 * ## One coverage implementation (decisions 1/2)
 *
 * The coverage sentence comes from `./coverage` — the same function Tier B's
 * `MapLeveragePanel` re-exports. Tier B and Tier C therefore word coverage
 * identically, never two different sentences for the same number.
 */

import type { JSX } from "react";

import type { Fixture } from "@/data/loadArtifact";

import { coverageSentence } from "./coverage";
import { RankedVetoList } from "./RankedVetoList";

/** Props of the Tier C section container (see the component doc). */
export interface RankedVetoPanelProps {
  /**
   * The fixture whose ranked veto list is displayed. This panel reads
   * `team_a.name`, `team_b.name`, `scoreline_labels`, `top_vetos` and
   * `coverage_mass`. It never re-derives anything from them (decision 7):
   * the coverage line is `coverageSentence(top_vetos.length,
   * coverage_mass)` and the rows are the existing `RankedVetoRow`
   * formatting.
   */
  fixture: Fixture;
  /**
   * Which element renders `RANKED_VETO_LABEL`: `"p"` (default) or `"h2"`
   * (when the match-detail page opts into a heading hierarchy). The visible
   * text is `RANKED_VETO_LABEL` either way.
   */
  labelAs?: "p" | "h2";
  /**
   * The `id` placed on the label element. Only meaningful when `labelAs` is
   * `"h2"` — the page sets its enclosing `<section>`'s `aria-labelledby`
   * to this id so the landmark points at the heading.
   */
  labelId?: string;
}

/**
 * The section label rendered above the coverage sentence: plain visible
 * text, exported so tests pin the exact copy (the `SECTION_LABEL` /
 * `RANKED_VETO_LABEL` precedent).
 */
export const RANKED_VETO_LABEL = "Likely vetos";

/**
 * Renders the Tier C section: label, shared coverage sentence, then the
 * ranked veto list (see the top-of-file notes).
 *
 * @param props.fixture - The fixture whose ranked veto list is displayed.
 * @param props.labelAs - `"p"` (default) or `"h2"` for the
 *   `RANKED_VETO_LABEL` element (the page chooses; see the prop doc).
 * @param props.labelId - The label element's `id` when `labelAs` is `"h2"`.
 * @returns A `<div>` stacking, in order: the `RANKED_VETO_LABEL` element (a
 *   `<p>` by default, an `<h2>` when `labelAs` is `"h2"`), the
 *   `coverageSentence` paragraph, and the `RankedVetoList` `<ol>` (always
 *   the last element child — decision 3). An empty `top_vetos` renders
 *   `NO_COVERAGE_SENTENCE` above an empty `<ol>`.
 * @throws Error — propagated from `RankedVetoList`/`RankedVetoRow` when a
 *   veto's vectors are malformed (the container itself only reads total
 *   helpers).
 */
export function RankedVetoPanel({
  fixture,
  labelAs = "p",
  labelId,
}: RankedVetoPanelProps): JSX.Element {
  const topVetoCount = fixture.top_vetos.length;

  return (
    <div className="flex flex-col gap-3">
      {/* Visible label; a plain <p> by default, an <h2> only when the
          match-detail page opts in via labelAs (the page owns the heading
          hierarchy, this panel stays neutral). */}
      {labelAs === "h2" ? (
        <h2 id={labelId} className="text-base font-medium">
          {RANKED_VETO_LABEL}
        </h2>
      ) : (
        <p className="text-base font-medium">{RANKED_VETO_LABEL}</p>
      )}
      <p className="max-w-prose text-sm">
        {coverageSentence(topVetoCount, fixture.coverage_mass)}
      </p>
      <RankedVetoList
        vetos={fixture.top_vetos}
        teamAName={fixture.team_a.name}
        teamBName={fixture.team_b.name}
        teamAId={fixture.team_a.id}
        teamBId={fixture.team_b.id}
        scorelineLabels={fixture.scoreline_labels}
      />
    </div>
  );
}
