/*
 * coverage.ts — the shared top-N coverage sentence for the match-detail
 * Tier B and Tier C panels (roadmap P15; presentation_layer.md §8:
 * "Show `coverage_mass` prominently wherever the ranked list or the
 * leverage table appears").
 *
 * `coverageSentence` and `NO_COVERAGE_SENTENCE` lived in
 * `MapLeveragePanel.tsx` until P15 (decision 1). They move here, behaviour
 * byte-identical, so the Tier B map-leverage panel and the Tier C
 * ranked-veto panel render the IDENTICAL sentence from ONE implementation.
 * That is what makes §8's prominence requirement hold "wherever either list
 * appears": the two tiers can never word the same number differently.
 *
 * `formatCoverageMass` is the shared percent rule (decision 1 and decision
 * 4): "under 1%" below half a percent, otherwise whole-percent
 * `formatPercent` from `./SeriesHeadline`. Both `coverageSentence` and the
 * P15 `reconciliationNote` consume it, so the threshold lives in exactly
 * one place and cannot drift between the tiers and the note.
 */

import { formatPercent } from "./SeriesHeadline";

/**
 * The coverage line shown when the artifact lists no likely vetos at all
 * (`top_vetos` empty). The "under 1%" floor would otherwise claim coverage
 * that does not exist, so the absence itself is stated plainly (review 073
 * finding 2). Exported so tests can pin the exact copy.
 */
export const NO_COVERAGE_SENTENCE =
  "No likely vetos are listed for this match.";

/**
 * Formats a coverage mass as a whole-percent string with a floor that never
 * claims "0%".
 *
 * The rule is shared by `coverageSentence` and the P15
 * `reconciliationNote` so the threshold lives in exactly one place
 * (decision 1 and decision 4): a mass below 0.005 (half a percent) reads
 * "under 1%" — a real-but-tiny coverage must never round down to "0%",
 * which would claim the model sees nothing when it sees a sliver.
 * Otherwise the value is formatted with `formatPercent` from
 * `./SeriesHeadline` (whole percent, ties round away from zero).
 *
 * @param mass - A coverage mass, normally in [0, 1].
 * @returns `"under 1%"` when `mass < 0.005`, otherwise
 *   `formatPercent(mass)`.
 * @throws Nothing.
 */
export function formatCoverageMass(mass: number): string {
  return mass < 0.005 ? "under 1%" : formatPercent(mass);
}

/**
 * Formats the coverage line shown adjacent to the table.
 *
 * Whole percent via `formatCoverageMass`, with one exception: a listing
 * with no vetos at all (`topVetoCount === 0`) returns
 * `NO_COVERAGE_SENTENCE`. The "under 1%" floor exists so a real-but-tiny
 * coverage never reads as "0%", and applying it to an empty listing would
 * claim coverage that does not exist (review 073 finding 2). A zero
 * coverage mass on a non-empty listing still renders "under 1%" by the
 * same floor rule. The sentence is scenario-shaped and states the top-N
 * limitation plainly (073 decision 9).
 *
 * @param topVetoCount - `fixture.top_vetos.length`: how many exact veto
 *   sequences the listing covers; 1 renders the singular "This veto", 0
 *   renders `NO_COVERAGE_SENTENCE`.
 * @param coverageMass - `fixture.coverage_mass`: the summed probability of
 *   those sequences, normally in [0, 1].
 * @returns `NO_COVERAGE_SENTENCE` when `topVetoCount` is 0 (or negative),
 *   `"This veto covers «pct» of all possible veto sequences."` when
 *   `topVetoCount === 1`, otherwise
 *   `"These «n» vetos cover «pct» of all possible veto sequences."`, where
 *   `«pct»` is `formatCoverageMass(coverageMass)`.
 * @throws Nothing.
 */
export function coverageSentence(
  topVetoCount: number,
  coverageMass: number,
): string {
  if (topVetoCount <= 0) {
    return NO_COVERAGE_SENTENCE;
  }
  const percent = formatCoverageMass(coverageMass);
  if (topVetoCount === 1) {
    return `This veto covers ${percent} of all possible veto sequences.`;
  }
  return (
    `These ${topVetoCount} vetos cover ${percent} of all possible ` +
    "veto sequences."
  );
}
