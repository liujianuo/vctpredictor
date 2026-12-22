/*
 * Specifics.tsx — the "Things that look like bugs but aren't" section of
 * the methodology page (P21b, D5; P38 conditional items).
 */

import type { JSX } from "react";

/** The fixed `id` the section's `aria-labelledby` points at. */
export const SPECIFICS_HEADING_ID = "methodology-four-things";

/** Props of the specifics section (see component doc). */
export interface SpecificsProps {
  /** `artifact.knobs.n_samples` (the sampled-veto count). */
  nSamples: number;
  /** `artifact.knobs.top_n` (the ranked-list length). */
  topN: number;
  /** `artifact.intervals_present` (whether bands ship). */
  intervalsPresent: boolean;
  /** `artifact.knobs.ci_level` (the band confidence level, e.g. 0.9). */
  ciLevel: number;
  /**
   * Whether the discrepancy item applies (a v1-shaped metrics summary
   * is present, i.e. `summary !== null && summary.map_model_form ===
   * undefined`); the item renders only when true.
   */
  showDiscrepancy: boolean;
}

/**
 * Renders the applicable specifics and the trailing Bo5/narrative
 * paragraph.
 *
 * @param props.nSamples - `artifact.knobs.n_samples`.
 * @param props.topN - `artifact.knobs.top_n`.
 * @param props.intervalsPresent - `artifact.intervals_present`; the
 *   uncertainty-ranges item renders only when this is true.
 * @param props.ciLevel - `artifact.knobs.ci_level`; rendered as the
 *   integer percentage in the uncertainty-ranges copy.
 * @param props.showDiscrepancy - whether the discrepancy item applies
 *   (a v1-shaped metrics summary is present); the item renders only
 *   when this is true.
 * @returns A `<section aria-labelledby>` with an `<h2>`, the sampled,
 *   optional asymmetry, coverage and optional discrepancy `<h3>` items
 *   (each with a `data-specific` hook), then one post-paragraph.
 * @throws Nothing — pure copy with interpolated knob values.
 */
export function Specifics({
  nSamples,
  topN,
  intervalsPresent,
  ciLevel,
  showDiscrepancy,
}: SpecificsProps): JSX.Element {
  return (
    <section aria-labelledby={SPECIFICS_HEADING_ID}>
      <h2 id={SPECIFICS_HEADING_ID} className="text-lg font-semibold">
        Things that look like bugs but aren&apos;t
      </h2>

      <div data-specific="sampled">
        <h3 className="text-base font-medium">Sampled versus exact</h3>
        <p className="text-sm text-muted">
          The overall series figure averages over {nSamples} sampled veto
          sequences. Each ranked veto on a match page uses an exact
          calculation. The two do not match exactly, and the match page&apos;s
          reconciliation note explains why.
        </p>
      </div>

      {intervalsPresent ? (
        <div data-specific="asymmetry">
          <h3 className="text-base font-medium">Uncertainty ranges</h3>
          <p className="text-sm text-muted">
            On a match page, each map result&apos;s percentage comes with a
            range in brackets, for example 41% (38–44%). The range spans the
            middle {Math.round(ciLevel * 100)}% of the map model&apos;s
            bootstrap refits: the model refitted on training matches resampled
            with replacement, each refit using the same temperature as the
            headline probability. The headline comes from the model fitted on
            all training matches, so a range can sit slightly off-centre from
            its percentage. Ranges are rounded outward to whole percentages.
            Each range covers one result on its own, so ranges should not be
            added together. They describe uncertainty in the fitted model
            only, not in the veto; the veto&apos;s effect is shown separately
            as the shaded bands on the series scoreline chart.
          </p>
        </div>
      ) : null}

      <div data-specific="coverage">
        <h3 className="text-base font-medium">Coverage</h3>
        <p className="text-sm text-muted">
          The match page lists the {topN} most likely of the 5,040 possible
          veto sequences. (5,040 is a structural constant: every format&apos;s
          veto is a full ordering of the seven-map pool, and 7! = 5,040.)
          Map leverage and the ranked list cover only that share; the match
          page shows the share.
        </p>
      </div>

      {showDiscrepancy ? (
        <div data-specific="discrepancy">
          <h3 className="text-base font-medium">
            Evaluation versus live discrepancy
          </h3>
          <p className="text-sm text-muted">
            The series evaluation fed the uncalibrated per-map model into the
            series simulation, while the live predictions use the
            temperature-scaled one. The published series evaluation numbers
            therefore differ slightly from what the same pipeline would
            produce live; the per-map numbers are for the deployed,
            temperature-scaled model. This is expected and documented, not a
            bug.
          </p>
        </div>
      ) : null}

      <p className="text-sm text-muted">
        Best-of-five forecasts are marked experimental on the match pages.
        The one-line match summaries come from fixed templates, not a
        language model.
      </p>
    </section>
  );
}
