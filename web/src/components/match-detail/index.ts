/*
 * index.ts — barrel for the match-detail Tier A/B/C components
 * (roadmap P12, P13a, P14 and P15).
 *
 * Exports ONLY the page-level containers and their prop types —
 * `OverallResultPanel` (P12 Tier A), `RankedVetoList` (P13a Tier C),
 * `MapLeveragePanel` (P14 Tier B), `RankedVetoPanel` (P15 Tier C section),
 * `MatchDetailView` (P15's composed match view), `Bo5Caveat` (P19's
 * experimental-format caveat, rendered inside `MatchDetailView`) and
 * `MapOutcomeList` (P46's visible per-map outcome percentages/ranges) — which
 * are what a future match-detail page consumes, mirroring the P11
 * `components/fixtures/index.ts` "only the page-level component is public"
 * convention and the P10 `charts/index.ts` single-import-site pattern.
 *
 * The internal pieces — `SeriesHeadline` (plus its `favouriteSide` /
 * `formatPercent` helpers), `SeriesDistributionChart`,
 * `EpistemicMapUncertainty` (plus its `toFourWayTuple` /
 * `toFourWayTupleOrNull` / `priorMapsLabel` / `INTERVALS_ABSENT_NOTE`
 * helpers), `FavouriteFlipNote`, `RankedVetoRow`, P13b's
 * `RankedVetoDetail` / `VetoActionSequence` / `VetoPerMapDetail` /
 * `VetoScorelineDetail`, P14's `MapLeverageGlyph` / `MapLeverageShapeKey`
 * (plus the panel's `coverageSentence` / `formatSwingPoints` /
 * `hasMeaningfulLeverage` helpers and its copy/threshold constants), and
 * P15's `coverage.ts` (plus `ReconciliationNote` / `reconciliationNote`
 * and `RankedVetoPanel`'s `RANKED_VETO_LABEL`) — are deliberately NOT
 * re-exported: nothing outside this directory needs them, so their
 * contracts are not frozen yet. Their tests import them directly from
 * their own files, matching the P10/P11/P12 test convention.
 */

export {
  OverallResultPanel,
  type OverallResultPanelProps,
} from "./OverallResultPanel";
export {
  RankedVetoList,
  type RankedVetoListProps,
} from "./RankedVetoList";
export {
  MapLeveragePanel,
  type MapLeveragePanelProps,
} from "./MapLeveragePanel";
export {
  RankedVetoPanel,
  type RankedVetoPanelProps,
} from "./RankedVetoPanel";
export {
  MatchDetailView,
  type MatchDetailViewProps,
} from "./MatchDetailView";
export {
  Bo5Caveat,
  type Bo5CaveatProps,
} from "./Bo5Caveat";
export {
  MapOutcomeList,
  type MapOutcomeListProps,
} from "./MapOutcomeList";
