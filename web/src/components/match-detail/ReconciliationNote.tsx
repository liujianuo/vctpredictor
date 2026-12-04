/*
 * ReconciliationNote.tsx — the P15 inline reconciliation note (roadmap P15;
 * presentation_layer.md §8).
 *
 * Two numbers on the match view will not agree: the headline
 * `overall.p_a_wins_series` (from M31 sampling) and any weighted reading of
 * the ranked entries' `p_a_wins_series` (exact M30 recursion, top-N only).
 * §8's third constraint is a short inline note — not only behind a link —
 * that names BOTH reasons. This component is that note.
 *
 * ## Copy lives in a pure function (decision 4)
 *
 * `reconciliationNote(topVetoCount, coverageMass, sampleCount)` returns the
 * exact string and is exported so tests pin the copy without rendering. The
 * component is a single `<p data-reconciliation-note>` with no accent, no
 * icon, no disclosure and no link — a quiet line of muted prose (decision
 * 4).
 *
 * ## Scenario-shaped branches (decision 4)
 *
 * - n > 1: names the sample count, the exact-vs-sampled contrast, and the
 *   top-N coverage percent (via `formatCoverageMass`, the same rule the
 *   coverage sentence uses).
 * - n = 1: "the single most likely veto" — never "the 1 most likely".
 * - n = 0: a coverage-free variant that names only the sampled headline and
 *   the fact that no vetos are listed; it never says "the 0 most likely".
 * - `sampleCount` ≤ 0 or non-finite: "averaged over sampled vetos" with no
 *   number (defensive; the schema requires a positive integer).
 *
 * The note deliberately never uses "add up"/"sum"/"total" (decision 3) and
 * never says "bug"/"error"/"inconsistent" — the figures are different for a
 * documented reason, not because the artifact is broken.
 */

import type { JSX } from "react";

import { formatCoverageMass } from "./coverage";

/** Props of the reconciliation note (see component doc). */
export interface ReconciliationNoteProps {
  /**
   * `fixture.top_vetos.length`: how many exact veto sequences are listed.
   * Drives the "top N" clause (or the no-vetos variant at 0).
   */
  topVetoCount: number;
  /**
   * `fixture.coverage_mass`: the summed probability of the listed
   * sequences, normally in [0, 1]. Rendered via `formatCoverageMass`, the
   * same "under 1%" / whole-percent rule as the coverage sentence.
   */
  coverageMass: number;
  /**
   * `artifact.knobs.n_samples`: how many M31 veto sequences the headline
   * was averaged over. ≤ 0 or non-finite renders the number-free clause.
   */
  sampleCount: number;
}

/**
 * Builds the "averaged over …" clause naming the headline's sampling.
 *
 * @param sampleCount - `artifact.knobs.n_samples`.
 * @returns `"averaged over «n» sampled vetos"` for a positive finite count
 *   (singular "veto" at exactly 1), and `"averaged over sampled vetos"`
 *   when the count is non-positive or non-finite.
 * @throws Nothing.
 */
function sampleClause(sampleCount: number): string {
  if (!Number.isFinite(sampleCount) || sampleCount <= 0) {
    return "averaged over sampled vetos";
  }
  if (sampleCount === 1) {
    return "averaged over 1 sampled veto";
  }
  return `averaged over ${sampleCount} sampled vetos`;
}

/**
 * Returns the reconciliation note copy for one fixture (see the top-of-file
 * notes for the branch rules).
 *
 * @param topVetoCount - `fixture.top_vetos.length`.
 * @param coverageMass - `fixture.coverage_mass`.
 * @param sampleCount - `artifact.knobs.n_samples`.
 * @returns The two-sentence note, or the shorter no-vetos variant when
 *   `topVetoCount` is 0 (or negative). Every non-empty branch names the
 *   sampled headline AND the exact-vs-sampled/top-N coverage reasons; the
 *   empty branch names the sampled headline and the absence of a listing.
 * @throws Nothing.
 */
export function reconciliationNote(
  topVetoCount: number,
  coverageMass: number,
  sampleCount: number,
): string {
  const sampled = sampleClause(sampleCount);

  if (topVetoCount <= 0) {
    return (
      `The headline is ${sampled}. No vetos are listed for this match.`
    );
  }

  const topPhrase =
    topVetoCount === 1
      ? "the single most likely veto"
      : `the ${topVetoCount} most likely vetos`;
  const coverage = formatCoverageMass(coverageMass);

  return (
    `The headline is ${sampled}, while each listed veto is calculated ` +
    `exactly, and the list shows only ${topPhrase} (${coverage} of all ` +
    "possible sequences). So the listed figures will not match the " +
    "headline exactly — the list is a ranking, not a breakdown."
  );
}

/**
 * Renders the inline reconciliation note (see the top-of-file notes).
 *
 * @param props.topVetoCount - `fixture.top_vetos.length`.
 * @param props.coverageMass - `fixture.coverage_mass`.
 * @param props.sampleCount - `artifact.knobs.n_samples`.
 * @returns A single quiet `<p data-reconciliation-note>` carrying the
 *   `reconciliationNote(...)` copy. No accent colour, icon, disclosure or
 *   link (decision 4).
 * @throws Nothing — `reconciliationNote` and its helpers are total over
 *   their numeric inputs.
 */
export function ReconciliationNote({
  topVetoCount,
  coverageMass,
  sampleCount,
}: ReconciliationNoteProps): JSX.Element {
  return (
    <p className="max-w-prose text-sm" data-reconciliation-note>
      {reconciliationNote(topVetoCount, coverageMass, sampleCount)}
    </p>
  );
}
