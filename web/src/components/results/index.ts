/*
 * index.ts — barrel for the P34 results feature tree.
 *
 * Exports the page-level containers and badge public surface (plus the
 * grouping helper and prop types) that the home page and match route
 * consume. The internal formatting helpers in `resultFormat.ts` stay
 * private to this directory and are imported directly by their tests.
 */

export {
  ResultsList,
  groupResultsByEvent,
  type ResultEventGroup,
  type ResultsListProps,
} from "./ResultsList";
export {
  ResultDetailView,
  type ResultDetailViewProps,
} from "./ResultDetailView";
export {
  ForecastKindBadge,
  FORECAST_KIND_COPY,
  forecastKindCopy,
  type ForecastKindBadgeProps,
} from "./ForecastKindBadge";
