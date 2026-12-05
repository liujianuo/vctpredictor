// interval-consistency.test.ts — P16 corpus consistency guard (plan item 5).
//
// D5 ("the intervals_present switch is applied the same way on every screen")
// rests on a wire-level precondition: `intervals_present === false` if and only
// if every interval field is null. If the corpus ever shipped an artifact
// whose flag and interval vectors disagreed, the every-screen test would
// report a UI bug that was actually an export bug. This file pins the
// precondition against the 7 committed corpus artifacts so the two stay
// distinguishable.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import type { Artifact, PerMap } from "@/data/loadArtifact";

/** The 7 committed presentation corpus fixtures. */
const CORPUS_FILES = [
  "dev_artifact.json",
  "edge_intervals_absent.json",
  "edge_low_coverage.json",
  "edge_off_season.json",
  "edge_stale_generated_at.json",
  "edge_unanimous_favourite.json",
  "edge_zero_backing.json",
];

/**
 * Reads one committed presentation fixture from the repo-root corpus.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact cast to `Artifact`.
 * @throws Propagates the fs error / JSON.parse error on missing/malformed
 *   content.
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

/**
 * Collects every `PerMap` record an artifact carries: the greedy veto's
 * `overall.per_map` plus every ranked veto's `per_map`. These are exactly the
 * places where a whisker can render (Tier A and expanded Tier C).
 *
 * @param artifact - The validated artifact to inspect.
 * @returns All `per_map` records in the artifact, in traversal order.
 * @throws Nothing.
 */
function allPerMaps(artifact: Artifact): PerMap[] {
  const perMaps: PerMap[] = [];
  for (const fixture of artifact.fixtures) {
    perMaps.push(...fixture.overall.per_map);
    for (const veto of fixture.top_vetos) {
      perMaps.push(...veto.per_map);
    }
  }
  return perMaps;
}

describe("corpus interval consistency", () => {
  it("pairs interval_low and interval_high: never one null and one set", () => {
    for (const file of CORPUS_FILES) {
      const artifact = readArtifact(file);
      for (const map of allPerMaps(artifact)) {
        expect((map.interval_low === null) === (map.interval_high === null)).toBe(
          true,
        );
      }
    }
  });

  it("sets intervals_present false iff every interval field is null", () => {
    for (const file of CORPUS_FILES) {
      const artifact = readArtifact(file);
      const perMaps = allPerMaps(artifact);
      if (artifact.intervals_present === false) {
        // The flag's own claim: no whisker can render anywhere.
        for (const map of perMaps) {
          expect(map.interval_low).toBeNull();
          expect(map.interval_high).toBeNull();
        }
      } else {
        // At least one entry carries a full interval, so a whisker WILL
        // render somewhere (the every-screen test's ">= 1" side).
        const full = perMaps.some(
          (map) => map.interval_low !== null && map.interval_high !== null,
        );
        expect(full).toBe(true);
      }
    }
  });
});
