/*
 * index.ts — barrel for the P41b event components.
 *
 * Exports the event metadata line, the Events-tab event section, the Past
 * events event section, and the date-only `DateRange` (plus their prop
 * types), mirroring the per-subtree barrel convention used by
 * `components/fixtures` and `components/results`.
 */

export { DateRange, type DateRangeProps } from "./DateRange";
export { EventMeta, type EventMetaProps } from "./EventMeta";
export { EventSection, type EventSectionProps } from "./EventSection";
export {
  PastEventSection,
  PAST_EVENT_PREVIEW,
  type PastEventSectionProps,
} from "./PastEventSection";
