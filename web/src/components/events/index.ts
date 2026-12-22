/*
 * index.ts — barrel for the P41b/P45 event components.
 *
 * Exports the event metadata line, the compact event list used by both
 * index pages, and the date-only `DateRange` (plus their prop types),
 * mirroring the per-subtree barrel convention used by
 * `components/fixtures` and `components/results`.
 */

export { DateRange, type DateRangeProps } from "./DateRange";
export { EventList, type EventListProps } from "./EventList";
export { EventMeta, type EventMetaProps } from "./EventMeta";
