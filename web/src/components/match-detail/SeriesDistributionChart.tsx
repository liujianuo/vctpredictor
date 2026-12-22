/*
 * SeriesDistributionChart.tsx — the series scoreline distribution plus the
 * veto-driven variance overlay for the P12 match-detail Tier A panel
 * (roadmap P12; presentation_layer.md §7.2 Tier A: "Veto-driven variance —
 * `mean_band_width` as the scalar, with per-scoreline bands
 * (`unweighted_band_low` / `high`) drawn as extent on the scoreline bars.
 * The bands are marginal per category, not a joint credible region — the
 * docstring says so and the UI must not imply otherwise.").
 *
 * ## Two representations of the same quantity, on purpose
 *
 * §7.2 lists the scalar AND the bands as separate deliverables, so this
 * component renders both: the P10 `ScorelineDistributionBar` with
 * `bandLow`/`bandHigh` passed straight through (each band draws as a soft
 * `BandExtent` region above that scoreline's bar), and, beneath the chart, a
 * visible DOM line naming `mean_band_width` numerically. The scalar is real
 * text, not a tooltip or an `aria-label`-only attribute — the same
 * "visible, not tooltipped" principle §7.2 sets for `n_games_backing`,
 * applied here to every scalar this milestone adds. The bands themselves
 * carry per-bar "spread lo–hi" `<title>` fallbacks from `BandExtent`.
 *
 * ## The anti-overclaim caption (plan item 3's recorded decision)
 *
 * The bands are the marginal per-scoreline veto spread across the sampled
 * veto sequences. Each band covers one scoreline on its own; the bands do
 * not combine into one range for the whole series, and reading them together
 * would claim uncertainty the sampler never estimated. §7.2 requires the UI
 * not to imply otherwise, so the caption is rendered unconditionally beside
 * the chart (visible text, never hidden behind a title) and its wording is
 * fixed here as a module-level constant so the exact sentence is greppable
 * from tests and from the P12 status.md record.
 *
 * ## Import path note (deviation from the plan's literal `@/` suggestion)
 *
 * The plan says to import the P10 primitives "from `@/components/charts`".
 * The barrel is used (`../charts`), but via a RELATIVE path, because
 * `vitest.config.ts` declares no `resolve.alias` for the `@/` prefix (the
 * alias is Next/tsconfig-only) — a `@/components/charts` VALUE import cannot
 * be resolved by the test runner and would fail every DOM test that imports
 * this component. Relative sibling imports are also what the P10/P11
 * components themselves use. The type-only `@/data/loadArtifact` imports
 * (erased by the compiler) keep the repo's existing alias convention.
 */

import type { JSX } from "react";

import { ScorelineDistributionBar } from "../charts";
import { VetoImpactIndicator } from "../fixtures/VetoImpactIndicator";
import type { VetoImpactLevel } from "@/data/loadArtifact";

/** Props of the series distribution chart (see component doc). */
export interface SeriesDistributionChartProps {
  /**
   * `overall.series_probabilities`: the best_of + 1 scoreline probabilities,
   * in `outcome_order` position order (never re-sorted). Must be parallel to
   * `labels`, `bandLow` and `bandHigh`.
   */
  probabilities: number[];
  /**
   * `fixture.scoreline_labels`: the derived display label per scoreline
   * category, read positionally. Must be parallel to `probabilities`.
   */
  labels: string[];
  /**
   * `overall.veto_sensitivity.unweighted_band_low`: lower band endpoint per
   * scoreline category, parallel to `probabilities`. Top-level
   * `veto_sensitivity` is never null (§6 / G6 only omits it on ranked
   * entries), so this is required here.
   */
  bandLow: number[];
  /**
   * `overall.veto_sensitivity.unweighted_band_high`: upper band endpoint per
   * scoreline category, parallel to `bandLow`.
   */
  bandHigh: number[];
  /**
   * `overall.veto_sensitivity.mean_band_width`: the scalar headline (the
   * mean of the per-veto band widths), rendered as visible text.
   */
  meanBandWidth: number;
  /**
   * `fixture.veto_impact`: the Python-computed display level, rendered as
   * the full veto-impact indicator in the figcaption.
   */
  vetoImpact: VetoImpactLevel;
}

/**
 * The static anti-overclaim caption §7.2 requires ("the UI must not imply
 * otherwise"), rewritten in plain language for P46: each shaded band is the
 * veto-driven shift of one scoreline on its own, and the bands do not
 * combine into a single range for the whole series.
 */
export const MARGINAL_BANDS_CAPTION =
  "The shaded band on each scoreline shows how much its chance shifts across the likely map vetoes. Each band covers one scoreline on its own; the bands don't combine into a single range for the whole series.";

/**
 * Renders the scoreline distribution with its veto-band overlay, the
 * `mean_band_width` scalar, and the marginal-not-joint caption (see the
 * top-of-file notes).
 *
 * @param props.probabilities - The series scoreline probabilities, in
 *   `outcome_order` position order.
 * @param props.labels - The parallel `scoreline_labels` tick labels.
 * @param props.bandLow - Lower band endpoints, passed straight through to
 *   `ScorelineDistributionBar` as `bandLow`.
 * @param props.bandHigh - Upper band endpoints, passed through as `bandHigh`.
 * @param props.meanBandWidth - The scalar, rendered as `"Mean veto band
 *   width: «0.00»"` in real DOM text beneath the chart.
 * @param props.vetoImpact - The Python-computed `low` | `moderate` | `high`
 *   level, rendered as the full `VetoImpactIndicator` above the scalar.
 * @returns A `<figure>` whose chart is a `ScorelineDistributionBar` (each bar
 *   carrying a soft band region and a "spread lo–hi" `<title>`), and whose
 *   `<figcaption>` carries the chart label, the scalar, and the plain
 *   veto-band caption (`MARGINAL_BANDS_CAPTION`) as visible text.
 * @throws Error — propagated from `ScorelineDistributionBar`, which fails
 *   loudly when `probabilities` is empty or when the label/band arrays are
 *   not parallel to it (a misaligned overlay must never render silently
 *   wrong).
 */
export function SeriesDistributionChart({
  probabilities,
  labels,
  bandLow,
  bandHigh,
  meanBandWidth,
  vetoImpact,
}: SeriesDistributionChartProps): JSX.Element {
  return (
    <figure className="flex flex-col gap-2">
      <ScorelineDistributionBar
        probabilities={probabilities}
        labels={labels}
        bandLow={bandLow}
        bandHigh={bandHigh}
      />
      <figcaption className="flex flex-col gap-1">
        <p className="text-base font-medium">Series scoreline distribution</p>
        <VetoImpactIndicator level={vetoImpact} variant="full" />
        <p className="text-sm">
          Mean veto band width: {meanBandWidth.toFixed(2)}
        </p>
        <p className="max-w-prose text-sm text-muted">
          {MARGINAL_BANDS_CAPTION}
        </p>
      </figcaption>
    </figure>
  );
}
