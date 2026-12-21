/*
 * ResultsList.tsx — the P34 results lists: grouped by event for legacy
 * consumers, and `ResultRowList` for a flat event-scoped list (P41b).
 *
 * The wire ships results newest first, so grouping by first-appearance
 * order keeps both the events and the rows inside each event newest first.
 * `ResultRowList` renders a plain `<ul>` of `ResultRow`s with no event
 * headings, for the Past events preview and the per-event page.
 */

import type { JSX } from "react";

import type { CompletedFixture } from "@/data/loadArtifact";

import { ResultRow } from "./ResultRow";

/** One event group produced by `groupResultsByEvent`. */
export interface ResultEventGroup {
  /** The event display string shared by the group's results. */
  event: string;
  /** The group's completed matches, in input order. */
  results: CompletedFixture[];
}

/**
 * Groups completed matches by event in first-appearance order.
 *
 * @param results - Completed match records (normally newest first).
 * @returns One `{ event, results }` group per distinct event, in the
 *   order each event first appears, preserving the input order inside each
 *   group.
 * @throws Nothing.
 */
export function groupResultsByEvent(
  results: CompletedFixture[],
): ResultEventGroup[] {
  const groups: ResultEventGroup[] = [];
  const byEvent = new Map<string, CompletedFixture[]>();
  for (const result of results) {
    let bucket = byEvent.get(result.event);
    if (bucket === undefined) {
      bucket = [];
      byEvent.set(result.event, bucket);
      groups.push({ event: result.event, results: bucket });
    }
    bucket.push(result);
  }
  return groups;
}

/** Props of the flat results row list (see `ResultRowList`). */
export interface ResultRowListProps {
  /** The completed match records to render, in input order. */
  results: CompletedFixture[];
}

/**
 * Renders a flat list of completed-match rows with no event headings.
 *
 * Used by the Past events preview and each per-event page (P41b), and by
 * `ResultsList` for each of its event groups. Input order is preserved.
 *
 * @param props.results - The completed match records to render.
 * @returns A `<ul>` containing one `ResultRow` (`<li>`) per entry, in
 *   input order. An empty array renders an empty `<ul>`.
 * @throws Nothing — `ResultRow` is pure presentation.
 */
export function ResultRowList({ results }: ResultRowListProps): JSX.Element {
  return (
    <ul className="flex flex-col">
      {results.map((result) => (
        <ResultRow key={result.match_id} result={result} />
      ))}
    </ul>
  );
}

/** Props of the grouped results list (see component doc). */
export interface ResultsListProps {
  /** The artifact's `results` array. */
  results: CompletedFixture[];
}

/**
 * Renders the grouped results list or its empty state.
 *
 * @param props.results - The artifact's `results` array.
 * @returns The empty-state paragraph when `results` is empty, otherwise
 *   one `<section aria-labelledby>` per event with an `<h3>` heading and a
 *   `<ul>` of `ResultRow` items.
 * @throws Nothing — `ResultRow` is pure presentation.
 */
export function ResultsList({ results }: ResultsListProps): JSX.Element {
  if (results.length === 0) {
    return <p className="text-sm text-muted">No finished matches yet.</p>;
  }

  const groups = groupResultsByEvent(results);
  return (
    <div className="flex flex-col gap-4">
      {groups.map((group, index) => {
        const headingId = `results-event-${index}`;
        return (
          <section key={group.event} aria-labelledby={headingId}>
            <h3 id={headingId} className="text-base font-semibold">
              {group.event}
            </h3>
            <ResultRowList results={group.results} />
          </section>
        );
      })}
    </div>
  );
}
