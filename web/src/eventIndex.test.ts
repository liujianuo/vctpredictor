// eventIndex.test.ts — P41b event-index helper tests backed by the
// committed presentation corpus.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import type { Artifact } from "@/data/loadArtifact";

import {
  assertEventIndex,
  countLabel,
  eventsWithStatus,
  findEvent,
  fixturesForEvent,
  homeFixtures,
  navSectionForEvent,
  regionLabel,
  resultsForEvent,
} from "./eventIndex";

/**
 * Reads one committed presentation fixture from the repo-root corpus.
 *
 * @param fileName - Basename of the fixture JSON.
 * @returns The parsed artifact cast to `Artifact`.
 * @throws Propagates the fs error / JSON.parse error on missing or
 *   malformed content.
 */
function readArtifact(fileName: string): Artifact {
  const fixturePath = path.join(
    process.cwd(),
    "..",
    "tests",
    "fixtures",
    "presentation",
    fileName,
  );
  return JSON.parse(readFileSync(fixturePath, "utf8")) as Artifact;
}

const DEV = readArtifact("dev_artifact.json");
const CORPUS_FILES = [
  "dev_artifact.json",
  "edge_intervals_absent.json",
  "edge_low_coverage.json",
  "edge_off_season.json",
  "edge_stale_generated_at.json",
  "edge_unanimous_favourite.json",
  "edge_zero_backing.json",
];

describe("homeFixtures", () => {
  it("maps home.match_ids to fixtures in that exact order", () => {
    const fixtures = homeFixtures(DEV);
    expect(fixtures.map((f) => f.match_id)).toEqual(DEV.home.match_ids);
  });

  it("throws naming the id when home.match_ids has a dangling id", () => {
    const broken: Artifact = {
      ...DEV,
      home: { ...DEV.home, match_ids: ["9101", "999999"] },
    };
    expect(() => homeFixtures(broken)).toThrow(/999999/);
  });
});

describe("eventsWithStatus", () => {
  it("selects current, upcoming and completed events in artifact order", () => {
    expect(eventsWithStatus(DEV, "current").map((e) => e.key)).toEqual(["9301"]);
    expect(eventsWithStatus(DEV, "upcoming").map((e) => e.key)).toEqual([
      "n-valorant-masters-example-2026-b7c60a43",
    ]);
    expect(eventsWithStatus(DEV, "completed").map((e) => e.key)).toEqual([
      "9300",
    ]);
  });
});

describe("findEvent", () => {
  it("finds an event by key and returns undefined for an unknown key", () => {
    expect(findEvent(DEV, "9301")?.name).toBe("VCT 2026 EMEA — Stage 3");
    expect(findEvent(DEV, "missing")).toBeUndefined();
  });
});

describe("fixturesForEvent / resultsForEvent", () => {
  it("returns the event's fixtures in artifact order", () => {
    expect(fixturesForEvent(DEV, "9301").map((f) => f.match_id)).toEqual([
      "9101",
      "9102",
      "9103",
    ]);
  });

  it("returns the event's results in artifact order", () => {
    expect(resultsForEvent(DEV, "9301").map((r) => r.match_id)).toEqual([
      "9201",
    ]);
  });
});

describe("assertEventIndex", () => {
  it("passes on every corpus file", () => {
    for (const file of CORPUS_FILES) {
      expect(() => assertEventIndex(readArtifact(file))).not.toThrow();
    }
  });

  it("throws on a dangling fixture event key", () => {
    const broken: Artifact = structuredClone(DEV);
    broken.fixtures[0].event_key = "missing";
    expect(() => assertEventIndex(broken)).toThrow(/missing/);
  });

  it("throws on a dangling result event key", () => {
    const broken: Artifact = structuredClone(DEV);
    broken.results[0].event_key = "missing";
    expect(() => assertEventIndex(broken)).toThrow(/missing/);
  });

  it("throws on a duplicate event key", () => {
    const broken: Artifact = structuredClone(DEV);
    const first = broken.events[0];
    broken.events.push({ ...first });
    expect(() => assertEventIndex(broken)).toThrow(/duplicate event key/);
  });
});

describe("navSectionForEvent", () => {
  it("returns past for completed or undefined, events otherwise", () => {
    const completed = DEV.events.find((e) => e.status === "completed");
    const current = DEV.events.find((e) => e.status === "current");
    const upcoming = DEV.events.find((e) => e.status === "upcoming");
    expect(navSectionForEvent(completed)).toBe("past");
    expect(navSectionForEvent(undefined)).toBe("past");
    expect(navSectionForEvent(current)).toBe("events");
    expect(navSectionForEvent(upcoming)).toBe("events");
  });
});

describe("regionLabel", () => {
  it("labels all five regions and null", () => {
    expect(regionLabel("emea")).toBe("EMEA");
    expect(regionLabel("americas")).toBe("Americas");
    expect(regionLabel("pacific")).toBe("Pacific");
    expect(regionLabel("china")).toBe("China");
    expect(regionLabel("international")).toBe("International");
    expect(regionLabel(null)).toBeNull();
  });
});

describe("countLabel", () => {
  it("uses the singular only for 1", () => {
    expect(countLabel(0, "result", "results")).toBe("0 results");
    expect(countLabel(1, "fixture", "fixtures")).toBe("1 fixture");
    expect(countLabel(2, "fixture", "fixtures")).toBe("2 fixtures");
  });
});
