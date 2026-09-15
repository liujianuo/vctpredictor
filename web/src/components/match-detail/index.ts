/*
 * index.ts — barrel for the P12 match-detail Tier A components (roadmap P12).
 *
 * Exports ONLY `OverallResultPanel` and its prop type: that is the single
 * component a future match-detail page consumes, mirroring the P11
 * `components/fixtures/index.ts` "only the page-level component is public"
 * convention and the P10 `charts/index.ts` single-import-site pattern.
 *
 * The internal Tier-A pieces — `SeriesHeadline` (plus its `favouriteSide` /
 * `formatPercent` helpers), `SeriesDistributionChart`,
 * `EpistemicMapUncertainty` and `FavouriteFlipNote` — are deliberately NOT
 * re-exported: nothing outside this directory needs them, so their contracts
 * are not frozen yet. Their tests import them directly from their own files,
 * matching the P10/P11 test convention.
 */

export {
  OverallResultPanel,
  type OverallResultPanelProps,
} from "./OverallResultPanel";
