/*
 * eventIndex.ts — pure event-index helpers over the contract v6 artifact
 * (task 130 / P41b, design decision D8).
 *
 * These helpers are a neutral leaf module like `routes.ts` and `time.ts`:
 * they take a validated `Artifact` and never render, so the Events, Past
 * events and per-event pages all derive the same ordered groups from one
 * place. Every function preserves artifact order and does no date
 * arithmetic — status, grouping and counts are computed in Python.
 */

import type {
  Artifact,
  CompletedFixture,
  EventRegion,
  EventStatus,
  EventSummary,
  Fixture,
} from "@/data/loadArtifact";

/**
 * Maps `artifact.home.match_ids` to their fixture records in display order.
 *
 * The wire `home.match_ids` array is already ordered by Python; this helper
 * never re-sorts or filters it. A dangling id is a contract violation that
 * must fail the static-export build loudly rather than silently dropping a
 * fixture from Home.
 *
 * @param artifact - The validated artifact to look fixtures up in.
 * @returns The fixtures named by `artifact.home.match_ids`, in that order.
 * @throws Error — when any id in `artifact.home.match_ids` is not present
 *   in `artifact.fixtures`; the message names the missing id.
 */
export function homeFixtures(artifact: Artifact): Fixture[] {
  const byId = new Map<string, Fixture>();
  for (const fixture of artifact.fixtures) {
    byId.set(fixture.match_id, fixture);
  }
  const ids = artifact.home.match_ids;
  const fixtures: Fixture[] = [];
  for (let i = 0; i < ids.length; i += 1) {
    const id = ids[i];
    const fixture = byId.get(id);
    if (fixture === undefined) {
      throw new Error(`homeFixtures: home.match_ids contains unknown id ${id}`);
    }
    fixtures.push(fixture);
  }
  return fixtures;
}

/**
 * Finds one event summary by its stable event key.
 *
 * @param artifact - The validated artifact to search.
 * @param key - The event's `key` wire value.
 * @returns The matching event summary, or `undefined` when no event has
 *   that key.
 * @throws Nothing.
 */
export function findEvent(
  artifact: Artifact,
  key: string,
): EventSummary | undefined {
  return artifact.events.find((event) => event.key === key);
}

/**
 * Selects the events with the given status, keeping artifact order.
 *
 * @param artifact - The validated artifact to filter.
 * @param status - The exact `EventSummary.status` value to keep.
 * @returns The matching events in `artifact.events` order.
 * @throws Nothing.
 */
export function eventsWithStatus(
  artifact: Artifact,
  status: EventStatus,
): EventSummary[] {
  return artifact.events.filter((event) => event.status === status);
}

/**
 * Lists an event's upcoming fixtures, keeping artifact order.
 *
 * @param artifact - The validated artifact to filter.
 * @param key - The event key whose fixtures are wanted.
 * @returns The fixtures whose `event_key` equals `key`, in artifact order.
 * @throws Nothing.
 */
export function fixturesForEvent(artifact: Artifact, key: string): Fixture[] {
  return artifact.fixtures.filter((fixture) => fixture.event_key === key);
}

/**
 * Lists an event's completed results, keeping artifact order.
 *
 * @param artifact - The validated artifact to filter.
 * @param key - The event key whose results are wanted.
 * @returns The results whose `event_key` equals `key`, in artifact order.
 * @throws Nothing.
 */
export function resultsForEvent(
  artifact: Artifact,
  key: string,
): CompletedFixture[] {
  return artifact.results.filter((result) => result.event_key === key);
}

/**
 * Verifies that the artifact's event index is internally consistent.
 *
 * Python's `validate_artifact` guarantees that every fixture and result
 * `event_key` appears in `events` and that `events` has no duplicate keys.
 * The TypeScript loader validates the schema only, so this cross-check is
 * called by the Events, Past events and event-page renders and by
 * `generateStaticParams`: a record can never silently vanish from the site
 * if that guarantee is ever broken.
 *
 * @param artifact - The validated artifact to check.
 * @returns Nothing.
 * @throws Error — when `artifact.events` contains a duplicate `key`, or
 *   when any fixture or result has an `event_key` not in `artifact.events`;
 *   the message names the offending key.
 */
export function assertEventIndex(artifact: Artifact): void {
  const keys = new Set<string>();
  for (const event of artifact.events) {
    if (keys.has(event.key)) {
      throw new Error(`assertEventIndex: duplicate event key ${event.key}`);
    }
    keys.add(event.key);
  }
  for (const fixture of artifact.fixtures) {
    if (!keys.has(fixture.event_key)) {
      throw new Error(
        `assertEventIndex: fixture ${fixture.match_id} references unknown event key ${fixture.event_key}`,
      );
    }
  }
  for (const result of artifact.results) {
    if (!keys.has(result.event_key)) {
      throw new Error(
        `assertEventIndex: result ${result.match_id} references unknown event key ${result.event_key}`,
      );
    }
  }
}

/**
 * Chooses which top-level navigation section owns an event's page or a
 * result page whose event is this event.
 *
 * A completed event lives in the Past events section; a current, upcoming
 * or missing event belongs to Events.
 *
 * @param event - The matched event summary, or `undefined` when the event
 *   cannot be found.
 * @returns `"past"` when `event` is completed or undefined, otherwise
 *   `"events"`.
 * @throws Nothing.
 */
export function navSectionForEvent(
  event: EventSummary | undefined,
): "events" | "past" {
  return event === undefined || event.status === "completed"
    ? "past"
    : "events";
}

/**
 * Converts an event region wire value to its display label.
 *
 * @param region - The event's `region` wire value, or `null` when unknown.
 * @returns `"EMEA"`, `"Americas"`, `"Pacific"`, `"China"` or
 *   `"International"` for the five region values, or `null` when `region`
 *   is `null`.
 * @throws Error — when a region string outside the contract vocabulary is
 *   passed (a schema/type drift that should fail loudly).
 */
export function regionLabel(region: EventRegion | null): string | null {
  if (region === null) {
    return null;
  }
  switch (region) {
    case "emea":
      return "EMEA";
    case "americas":
      return "Americas";
    case "pacific":
      return "Pacific";
    case "china":
      return "China";
    case "international":
      return "International";
    default: {
      const unexpected: never = region;
      throw new Error(`regionLabel: unexpected region ${String(unexpected)}`);
    }
  }
}

/**
 * Formats a count with its singular or plural noun, e.g. `"1 fixture"` or
 * `"4 fixtures"`.
 *
 * @param n - The non-negative count to display.
 * @param singular - The noun used when `n === 1`.
 * @param plural - The noun used for every other value of `n`.
 * @returns `` `${n} ${n === 1 ? singular : plural}` ``.
 * @throws Nothing.
 */
export function countLabel(
  n: number,
  singular: string,
  plural: string,
): string {
  return `${n} ${n === 1 ? singular : plural}`;
}
