/*
 * FixtureList.tsx — the container for the P11 fixture-list screen (roadmap
 * P11; presentation_layer.md §7.1).
 *
 * Takes the artifact's top-level `fixtures` array and renders one
 * `FixtureRow` per entry when it is non-empty, or the designed off-season
 * `EmptyState` (item 6) when `fixtures.length === 0`. It is the only
 * component this subtree exports from the `components/fixtures/` barrel
 * (`index.ts`), because it is the only piece `page.tsx` consumes.
 *
 * Scope notes: this is a flat list. P13a's row expand/collapse and any
 * per-map/per-veto detail are later milestones; decision H (dropping
 * already-played fixtures) is an export-side concern, so this container
 * trusts the array it is given.
 */

import type { JSX } from "react";

import type { Fixture } from "@/data/loadArtifact";

import { EmptyState } from "./EmptyState";
import { FixtureRow } from "./FixtureRow";

/** Props of the fixture list container (see component doc). */
export interface FixtureListProps {
  /**
   * The artifact's top-level `fixtures` array. An empty array selects the
   * off-season empty state; `match_id` is used as each row's React key.
   */
  fixtures: Fixture[];
  /**
   * Whether each row includes its event name in the metadata line
   * (default `true`). Passed straight through to `FixtureRow` (P41b).
   */
  showEvent?: boolean;
}

/**
 * Renders the fixture list or the off-season empty state.
 *
 * @param props.fixtures - The artifact's `fixtures` array.
 * @param props.showEvent - Whether each row includes the event name
 *   (default `true`).
 * @returns An off-season `<section>` when `fixtures` is empty, otherwise a
 *   `<ul>` with one `FixtureRow` (`<li>`) per fixture in artifact order. No
 *   sorting is performed — order is the artifact's.
 * @throws Nothing — `FixtureRow` and `EmptyState` are pure presentation.
 */
export function FixtureList({
  fixtures,
  showEvent = true,
}: FixtureListProps): JSX.Element {
  if (fixtures.length === 0) {
    return <EmptyState />;
  }

  return (
    <ul className="flex flex-col">
      {fixtures.map((fixture) => (
        <FixtureRow
          key={fixture.match_id}
          fixture={fixture}
          showEvent={showEvent}
        />
      ))}
    </ul>
  );
}
