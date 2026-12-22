// @vitest-environment happy-dom
// VetoPerMapDetail.test.tsx — P13b DOM tests for a ranked veto's per-map
// section (plan item 3's three cases: empty per_map, populated per_map with
// null intervals, and a synthetic non-null-interval map).
//
// Environment note: happy-dom per vitest.config.ts. Assertions are
// structural/textual. Fixture values are read from the committed P7b corpus.
//
// What each case pins:
//   (a) dev_artifact — every top_vetos entry has per_map: [], so the visible
//       fallback sentence renders and no four-way bar exists;
//   (b) edge_low_coverage — one populated map (Lotus, 6 prior games) renders
//       its caption and four-way bar, with NO whiskers because the intervals
//       are null;
//   (c) a synthetic PerMap built from a real shape with non-null
//       interval_low/interval_high — whiskers DO render (decision 10: no
//       committed fixture exercises populated RankedVeto per_map intervals).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact, PerMap } from "@/data/loadArtifact";

import { EMPTY_PER_MAP_NOTE, VetoPerMapDetail } from "./VetoPerMapDetail";

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from), typed as the
 * production `Artifact`.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact cast to `Artifact` (values come from the
 *   committed file).
 * @throws Propagates the fs error when the fixture is missing/unreadable,
 *   and any JSON.parse error on malformed content — a broken fixture must
 *   fail these tests loudly.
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

/** All <title> texts inside a rendered container, for structural assertions. */
function titles(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll("title")).map(
    (title) => title.textContent ?? "",
  );
}

const DEV = readArtifact("dev_artifact.json");
const DEV_FIXTURE = DEV.fixtures[0];
const LOW = readArtifact("edge_low_coverage.json");
const LOW_FIXTURE = LOW.fixtures[0];

describe("VetoPerMapDetail — empty per_map (dev_artifact)", () => {
  it("renders the visible fallback sentence and no four-way bar", () => {
    expect(DEV_FIXTURE.top_vetos[0].per_map).toEqual([]);
    const { container } = render(
      <VetoPerMapDetail
        perMap={DEV_FIXTURE.top_vetos[0].per_map}
        teamAName={DEV_FIXTURE.team_a.name}
        teamBName={DEV_FIXTURE.team_b.name}
      />,
    );
    expect(container.textContent).toContain(EMPTY_PER_MAP_NOTE);
    expect(container.querySelectorAll("svg").length).toBe(0);
    expect(container.querySelectorAll("li").length).toBe(0);
  });
});

describe("VetoPerMapDetail — populated per_map with null intervals", () => {
  it("renders the caption and bar but no whiskers", () => {
    const veto = LOW_FIXTURE.top_vetos[0];
    expect(veto.per_map.length).toBe(1);
    expect(veto.per_map[0].map_name).toBe("Lotus");
    expect(veto.per_map[0].interval_low).toBeNull();
    expect(veto.per_map[0].interval_high).toBeNull();

    const { container } = render(
      <VetoPerMapDetail
        perMap={veto.per_map}
        teamAName={LOW_FIXTURE.team_a.name}
        teamBName={LOW_FIXTURE.team_b.name}
      />,
    );

    expect(container.textContent).toContain("Lotus — 6 prior maps");
    expect(container.querySelectorAll("svg").length).toBe(1);
    // The four visible outcome items still render, with no ranges.
    expect(container.querySelectorAll("[data-map-outcome]").length).toBe(4);
    expect(container.querySelectorAll("[data-outcome-range]").length).toBe(0);
    // No interval whiskers: no "range lo–hi%" <title> and no whisker line
    // (the only other <line> elements are OT hatch stripes, which carry
    // `stroke-opacity`).
    expect(
      titles(container).filter((title) => title.startsWith("range ")),
    ).toEqual([]);
    const whiskerLines = Array.from(container.querySelectorAll("line")).filter(
      (line) =>
        line.getAttribute("stroke-opacity") === null &&
        !line.hasAttribute("data-segment-separator"),
    );
    expect(whiskerLines.length).toBe(0);
    expect(container.textContent).not.toContain(EMPTY_PER_MAP_NOTE);
  });
});

describe("VetoPerMapDetail — synthetic non-null intervals (decision 10)", () => {
  it("draws one whisker per segment when intervals are populated", () => {
    const base = LOW_FIXTURE.top_vetos[0].per_map[0];
    const withIntervals: PerMap = {
      ...base,
      interval_low: [0.1, 0.05, 0.05, 0.15],
      interval_high: [0.6, 0.3, 0.3, 0.5],
    };

    const { container } = render(
      <VetoPerMapDetail
        perMap={[withIntervals]}
        teamAName={LOW_FIXTURE.team_a.name}
        teamBName={LOW_FIXTURE.team_b.name}
      />,
    );

    const intervalTitles = titles(container).filter((title) =>
      title.startsWith("range "),
    );
    expect(intervalTitles.length).toBe(4);
    expect(intervalTitles).toContain("range 10–60%");
    // The visible outcome list carries the same four ranges.
    const ranges = Array.from(
      container.querySelectorAll("[data-outcome-range]"),
    ).map((span) => span.textContent ?? "");
    expect(ranges.length).toBe(4);
    expect(ranges.some((text) => text.includes("10–60%"))).toBe(true);
    // 4 whiskers x 3 line elements (main span + 2 caps).
    const whiskerLines = Array.from(container.querySelectorAll("line")).filter(
      (line) =>
        line.getAttribute("stroke-opacity") === null &&
        !line.hasAttribute("data-segment-separator"),
    );
    expect(whiskerLines.length).toBe(12);
  });
});
