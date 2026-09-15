/*
 * index.ts — barrel for the match-detail Tier A + Tier C components
 * (roadmap P12 and P13a).
 *
 * Exports ONLY the two page-level containers and their prop types —
 * `OverallResultPanel` (P12 Tier A) and `RankedVetoList` (P13a Tier C) —
 * which are what a future match-detail page consumes, mirroring the P11
 * `components/fixtures/index.ts` "only the page-level component is public"
 * convention and the P10 `charts/index.ts` single-import-site pattern.
 *
 * The internal pieces — `SeriesHeadline` (plus its `favouriteSide` /
 * `formatPercent` helpers), `SeriesDistributionChart`,
 * `EpistemicMapUncertainty` (plus its `toFourWayTuple` /
 * `toFourWayTupleOrNull` / `priorMapsLabel` helpers), `FavouriteFlipNote`,
 * `RankedVetoRow`, and P13b's `RankedVetoDetail` /
 * `VetoActionSequence` / `VetoPerMapDetail` / `VetoScorelineDetail` — are
 * deliberately NOT re-exported: nothing outside this directory needs them, so
 * their contracts are not frozen yet. Their tests import them directly from
 * their own files, matching the P10/P11 test convention.
 */

export {
  OverallResultPanel,
  type OverallResultPanelProps,
} from "./OverallResultPanel";
export {
  RankedVetoList,
  type RankedVetoListProps,
} from "./RankedVetoList";
