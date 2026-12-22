/*
 * EpistemicMapUncertainty.tsx — the per-map epistemic-uncertainty section for
 * the P12 match-detail Tier A panel (roadmap P12; presentation_layer.md §7.2
 * Tier A: "Epistemic uncertainty — from `per_map[].interval_*` when
 * populated, and `n_games_backing` always. When `intervals_present` is
 * false, the view shows backing counts alone rather than an empty slot.").
 *
 * ## One row per played map, never conditionally hidden
 *
 * Each `overall.per_map` entry renders as one row: a visible caption naming
 * the map and its `n_games_backing` count, above the P10 four-way
 * `FourWayDistributionBar` fed that map's `probabilities` (and its
 * `interval_low` / `interval_high` when populated), followed by the visible
 * `MapOutcomeList` giving each outcome's percentage and range (P46). The row
 * renders UNCONDITIONALLY — the caption, bar and outcome list are always
 * present, and only the range text/whisker layer disappears when an interval
 * is null. The section label is the plain-language "How sure the model is,
 * by map"; a per-map caption explains the ranges when `intervalsPresent` is
 * true and an absence note replaces it when false.
 *
 * ## `intervalsPresent` is NOT dead: it drives an explicit absence note
 *
 * The whisker suppression itself is driven by the interval arrays being
 * `null` (the P10 primitive's existing, tested behaviour — nullable means
 * "not computed", never zero), NOT by branching on this prop, and P12
 * assumption 3 forbids re-deriving `intervalsPresent` on the frontend. The
 * prop is still consumed: when it is `false` the section renders one
 * explicit visible sentence stating that uncertainty ranges are not
 * available for these forecasts and that the backing counts are shown without
 * them. A reader (sighted or using assistive tech) therefore learns WHY the
 * whiskers are missing instead of seeing a silently reduced chart. The
 * sentence is real DOM text, per the "visible, not tooltipped" rule this
 * milestone applies to every scalar it adds. (Recorded as P12's decision on
 * plan item 4's "used for an explicit assistive-tech note ... or removed if
 * truly redundant" fork: kept, and used for a visible note.)
 *
 * ## Colour
 *
 * No new colour or texture encoding: the four-way bar reuses P10's existing
 * A/B colour channel plus the regulation/overtime texture channel, so the
 * four outcome states stay distinguishable exactly as §7.2 requires
 * (tokens.md: colour/texture alone is a single channel).
 */

import type { JSX } from "react";

import type { PerMap } from "@/data/loadArtifact";

import { FourWayDistributionBar } from "../charts";
import { MapOutcomeList } from "./MapOutcomeList";

/** Props of the per-map epistemic-uncertainty section (see component doc). */
export interface EpistemicMapUncertaintyProps {
  /**
   * `overall.per_map`: the greedy veto's played maps in play order. Each
   * entry becomes one row (map name + backing count + four-way bar).
   */
  perMap: PerMap[];
  /** Team A's display name, used as the four-way bar's team-A segment label. */
  teamAName: string;
  /** Team B's display name, used as the four-way bar's team-B segment label. */
  teamBName: string;
  /**
   * `artifact.intervals_present`, passed straight through by the caller
   * (assumption 3: the frontend never re-derives it). When `false`, one
   * explicit note explains that interval estimates are unavailable; it does
   * NOT gate the whiskers, which are suppressed by the null interval arrays.
   */
  intervalsPresent: boolean;
}

/**
 * The visible per-map caption rendered when `intervalsPresent` is true
 * (P46, D5). Plain-language explanation of the percentages and the refit
 * range drawn under each bar; "range" is the model-uncertainty word, kept
 * distinct from the veto "spread" wording on the series chart.
 */
export const MAP_RANGES_CAPTION =
  "Each percentage is the model's chance of that result on that map. The range in brackets, also drawn as a thin line under the bar, shows how much that chance moved when the model was retrained many times on different samples of past matches. A wider range means the model is less sure. Each range covers one result on its own, so don't add ranges together or read them as a set.";

/**
 * The exact absence note rendered when `intervalsPresent` is false: it names
 * the missing quantity and the fallback the reader is looking at.
 */
export const INTERVALS_ABSENT_NOTE =
  "Uncertainty ranges are not available for these forecasts, so each map's percentages are shown without them. The prior-map count beside each map shows how much past data backs it.";

/**
 * Narrows a wire probability / interval vector to the length-4 tuple
 * `FourWayDistributionBar` requires.
 *
 * The wire `PerMap` types declare these as `number[]` (the TS types are an
 * honest supertype of what ajv accepts — see `loadArtifact.ts`'s Q1 note),
 * while the four-way encoding only exists for the four fixed outcome
 * categories. The contract pins all three vectors to exactly 4 entries, so a
 * wrong length means the payload and this view disagree about the outcome
 * vocabulary; padding or truncating would misattribute probability mass, so
 * this fails loudly instead.
 *
 * Exported (P13b) so `VetoPerMapDetail` can narrow a ranked veto's
 * `PerMap` vectors the same way instead of reimplementing the check — the
 * sibling-export convention P12 already used for `favouriteSide` /
 * `formatPercent`.
 *
 * @param values - A wire vector from `PerMap.probabilities`,
 *   `PerMap.interval_low` or `PerMap.interval_high`.
 * @returns The same four values as a fixed-length tuple.
 * @throws Error — when `values.length` is not exactly 4.
 */
export function toFourWayTuple(
  values: number[],
): [number, number, number, number] {
  if (values.length !== 4) {
    throw new Error(
      `FourWayDistributionBar requires exactly 4 values per outcome vector, got ${values.length}`,
    );
  }
  return [values[0], values[1], values[2], values[3]];
}

/**
 * Nullable counterpart of `toFourWayTuple` for the interval vectors, where
 * `null` is the wire's "not computed" marker (never zero).
 *
 * Exported (P13b) alongside `toFourWayTuple` for `VetoPerMapDetail` reuse.
 *
 * @param values - `PerMap.interval_low` or `PerMap.interval_high` (null when
 *   no bootstrap replicates were available for that map).
 * @returns `null` when `values` is null, otherwise the length-4 tuple.
 * @throws Error — propagated from `toFourWayTuple` when a non-null vector is
 *   not exactly 4 entries long (a malformed interval must not be dropped
 *   silently).
 */
export function toFourWayTupleOrNull(
  values: number[] | null,
): [number, number, number, number] | null {
  return values === null ? null : toFourWayTuple(values);
}

/**
 * Renders the backing-count text for one map, pluralising correctly so a
 * count of 1 does not read as "1 prior maps" and 0 is stated explicitly
 * rather than omitted.
 *
 * Exported (P13b) so `VetoPerMapDetail` reuses this exact phrasing for a
 * ranked veto's per-map rows rather than inventing a second caption format
 * (plan decision 5).
 *
 * @param nGamesBacking - `PerMap.n_games_backing`: `min(games_a, games_b)`
 *   as-of, map-specific game count (a non-negative integer per the schema).
 * @returns `"«n» prior map"` when the count is 1, otherwise
 *   `"«n» prior maps"` (so 0 renders as "0 prior maps", never blank).
 * @throws Nothing.
 */
export function priorMapsLabel(nGamesBacking: number): string {
  return `${nGamesBacking} prior ${nGamesBacking === 1 ? "map" : "maps"}`;
}

/**
 * Renders the per-map epistemic section: one row per played map, each with a
 * visible backing-count caption and the four-way outcome distribution (see
 * the top-of-file notes, including the `intervalsPresent` decision).
 *
 * @param props.perMap - The fixture's `overall.per_map` entries, rendered in
 *   play order (never re-sorted); `map_name` is the React row key.
 * @param props.teamAName - Team A's display name, used as the bar's team-A
 *   segment label.
 * @param props.teamBName - Team B's display name, used as the bar's team-B
 *   segment label.
 * @param props.intervalsPresent - Whether the artifact carries epistemic
 *   intervals; when `false` one visible absence note is rendered above the
 *   rows. Does not gate the bars or the whiskers.
 * @returns A `<div>` containing the section label ("How sure the model is,
 *   by map"), the per-map caption (`MAP_RANGES_CAPTION`) when
 *   `intervalsPresent` is true or the absence note (`INTERVALS_ABSENT_NOTE`)
 *   when false, and a `<ul>` with one `<li>` per map (caption +
 *   `FourWayDistributionBar` + `MapOutcomeList` showing the four visible
 *   outcome percentages with their ranges). The bar's `<title>` carries the
 *   full per-segment percentage breakdown and its `IntervalWhiskers` carry
 *   "range lo–hi%" `<title>`s when that map's intervals are populated.
 * @throws Error — propagated from `toFourWayTuple` when a map's
 *   `probabilities`/interval vector is not 4 entries long.
 */
export function EpistemicMapUncertainty({
  perMap,
  teamAName,
  teamBName,
  intervalsPresent,
}: EpistemicMapUncertaintyProps): JSX.Element {
  return (
    <div className="flex flex-col gap-3">
      {/* Plain visible label, deliberately not an <h2>/<h3>: P12 does not own
          the match-detail page's heading hierarchy (assumption 1 — no route
          is wired here), so committing to a heading level now would risk
          colliding with whichever milestone hosts this panel. */}
      <p className="text-base font-medium">How sure the model is, by map</p>
      {intervalsPresent ? (
        <p className="max-w-prose text-sm text-muted">
          {MAP_RANGES_CAPTION}
        </p>
      ) : (
        <p className="max-w-prose text-sm text-muted">
          {INTERVALS_ABSENT_NOTE}
        </p>
      )}
      <ul className="flex flex-col gap-4">
        {perMap.map((map) => {
          const probabilities = toFourWayTuple(map.probabilities);
          const intervalLow = toFourWayTupleOrNull(map.interval_low);
          const intervalHigh = toFourWayTupleOrNull(map.interval_high);
          return (
            <li key={map.map_name} className="flex flex-col gap-1">
              <p className="text-sm">
                {map.map_name} — {priorMapsLabel(map.n_games_backing)}
              </p>
              <FourWayDistributionBar
                probabilities={probabilities}
                intervalLow={intervalLow}
                intervalHigh={intervalHigh}
                teamALabel={teamAName}
                teamBLabel={teamBName}
              />
              <MapOutcomeList
                probabilities={probabilities}
                intervalLow={intervalLow}
                intervalHigh={intervalHigh}
                teamAName={teamAName}
                teamBName={teamBName}
              />
            </li>
          );
        })}
      </ul>
    </div>
  );
}
