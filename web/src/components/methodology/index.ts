/*
 * index.ts — barrel for the P21b methodology feature subtree.
 *
 * Exports only the page-level pieces: the `readMetricsSummary` narrowing
 * gate (and its `MetricsSummaryV1` type) and the five section components
 * the page composes. Nothing outside this directory needs the individual
 * formatting helpers, so they stay private to their own files.
 */

export {
  readMetricsSummary,
  type MetricsSummaryV1,
} from "./metricsSummary";
export { ArchitectureSection } from "./ArchitectureSection";
export {
  PastForecastsSection,
  DailyRetrainSection,
  PAST_FORECASTS_ID,
  DAILY_RETRAIN_ID,
} from "./PastForecastsSection";
export { MetricsEmpty } from "./MetricsEmpty";
export { MetricsTables } from "./MetricsTables";
export { Specifics } from "./Specifics";
export { ScaleCaveat } from "./ScaleCaveat";
