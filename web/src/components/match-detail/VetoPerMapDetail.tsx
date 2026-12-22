/*
 * VetoPerMapDetail.tsx — the per-map distribution section for the P13b Tier C
 * expanded per-veto detail (roadmap P13b; presentation_layer.md §7.2 Tier C
 * "Expanded": the played maps with the four-way outcome distribution and
 * "its interval when present", plus the inline, never-tooltipped
 * `n_games_backing` count).
 *
 * ## One row per played map, reusing the P12 caption convention (decision 5)
 *
 * Each `veto.per_map` entry renders as one row: a visible caption naming the
 * map and its `n_games_backing` count (via `priorMapsLabel`, exported from
 * `EpistemicMapUncertainty` — decision 2/5 reject a second phrasing), above
 * the P10 `FourWayDistributionBar` fed that map's `probabilities` (and its
 * `interval_low`/`interval_high` when populated), followed by `MapOutcomeList`
 * with the visible outcome percentages and ranges. The bar itself is reused
 * unchanged, so P10's A/B-colour + regulation/overtime-texture encoding and
 * its "four distinguishable states" guarantee carry over with no new work
 * (decision 4).
 *
 * ## Whiskers exactly when the intervals are non-null (decision 4)
 *
 * `toFourWayTupleOrNull` maps the nullable wire interval arrays straight
 * through, so the whisker layer renders exactly when that map carries
 * intervals and is suppressed when it does not. Nullable means "not
 * computed", never zero. Unlike Tier A's `EpistemicMapUncertainty`, this
 * section deliberately adds NO "intervals absent" prose: §7.2's Tier C bullet
 * asks only for the interval when present, and the artifact-wide
 * `intervals_present` messaging is already owned by Tier A — repeating it per
 * map per expanded row would be noise.
 *
 * ## Empty `per_map` is real data, not a defensive guard (decision 6)
 *
 * Every `top_vetos` entry in the committed `dev_artifact.json` has
 * `per_map: []`, while the other edge fixtures populate it. An empty listing
 * therefore renders one explicit visible sentence rather than a blank slot,
 * mirroring P13a's collapsed-row em-dash fallback but as whole-section prose.
 */

import type { JSX } from "react";

import type { PerMap } from "@/data/loadArtifact";

import { FourWayDistributionBar } from "../charts";
import { MapOutcomeList } from "./MapOutcomeList";
import {
  priorMapsLabel,
  toFourWayTuple,
  toFourWayTupleOrNull,
} from "./EpistemicMapUncertainty";

/** Props of the per-map section of a ranked veto's expanded detail. */
export interface VetoPerMapDetailProps {
  /**
   * `RankedVeto.per_map`: this veto's played maps, in play order. Each entry
   * becomes one row (map name + backing count + four-way bar). An empty array
   * renders the fallback sentence instead.
   */
  perMap: PerMap[];
  /** Team A's display name, used as the four-way bar's team-A segment label. */
  teamAName: string;
  /** Team B's display name, used as the four-way bar's team-B segment label. */
  teamBName: string;
}

/**
 * The exact fallback sentence rendered when a veto has no per-map detail
 * (the `dev_artifact.json` shape). Exported so the test can pin the copy.
 */
export const EMPTY_PER_MAP_NOTE =
  "No per-map detail is available for this veto.";

/**
 * Renders one ranked veto's per-map outcome distributions (see the
 * top-of-file notes).
 *
 * @param props.perMap - This veto's `per_map` entries, rendered in play
 *   order (never re-sorted); `map_name` is the React row key.
 * @param props.teamAName - Team A's display name, used as the bar's team-A
 *   segment label.
 * @param props.teamBName - Team B's display name, used as the bar's team-B
 *   segment label.
 * @returns A `<ul>` with one `<li>` per map (visible caption +
 *   `FourWayDistributionBar` with whiskers exactly when that map's
 *   `interval_low`/`interval_high` are non-null + `MapOutcomeList` showing
 *   the four visible outcome percentages and ranges), or the single visible
 *   `EMPTY_PER_MAP_NOTE` sentence when `perMap` is empty.
 * @throws Error — propagated from `toFourWayTuple` when a map's
 *   `probabilities` or a non-null interval vector is not 4 entries long (the
 *   payload and the view disagree about the outcome vocabulary; failing
 *   loudly beats misattributing probability mass).
 */
export function VetoPerMapDetail({
  perMap,
  teamAName,
  teamBName,
}: VetoPerMapDetailProps): JSX.Element {
  if (perMap.length === 0) {
    return <p className="text-sm text-muted">{EMPTY_PER_MAP_NOTE}</p>;
  }

  return (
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
  );
}
