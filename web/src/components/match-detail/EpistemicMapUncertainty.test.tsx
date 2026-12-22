// @vitest-environment happy-dom
// EpistemicMapUncertainty.test.tsx — P12 DOM tests for the per-map epistemic
// section (plan item 4's three cases: dev fixture with intervals,
// edge_intervals_absent, edge_zero_backing).
//
// Environment note: happy-dom per vitest.config.ts. Assertions are
// structural/textual. Fixture values are read from the committed P7b corpus.
//
// What each case pins:
//   (a) dev_artifact — whisker "range lo–hi%" <title>s render for the maps
//       that have intervals, and every map's backing count is shown;
//   (b) edge_intervals_absent — no range <title> and no <line> (whisker)
//       element renders, yet every backing count still renders and the
//       explicit absence note is shown (plan item 4's decision);
//   (c) edge_zero_backing — the count 0 is stated explicitly and the
//       four-way bar still renders its four proportionate segments.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact, Fixture } from "@/data/loadArtifact";

import {
  EpistemicMapUncertainty,
  INTERVALS_ABSENT_NOTE,
  MAP_RANGES_CAPTION,
} from "./EpistemicMapUncertainty";

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from), typed as the
 * production `Artifact`.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact cast to `Artifact`.
 * @throws Propagates the fs error when the fixture is missing/unreadable,
 *   and any JSON.parse error on malformed content.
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
const DEV_FIXTURE = DEV.fixtures[0];
const ABSENT = readArtifact("edge_intervals_absent.json");
const ZERO_BACKING = readArtifact("edge_zero_backing.json");

/** All <title> texts inside a rendered container, for structural assertions. */
function titles(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll("title")).map(
    (title) => title.textContent ?? "",
  );
}

/**
 * Renders the section for one fixture with the given `intervalsPresent`
 * flag, with the team names taken from that fixture.
 *
 * @param fixture - The fixture whose `overall.per_map` is rendered.
 * @param intervalsPresent - Value of `artifact.intervals_present` to pass.
 * @returns The rendered container from `@testing-library/react`.
 * @throws Error — propagated from the component when a per-map vector is not
 *   4 entries long (should not happen for the committed corpus).
 */
function renderSection(fixture: Fixture, intervalsPresent: boolean) {
  return render(
    <EpistemicMapUncertainty
      perMap={fixture.overall.per_map}
      teamAName={fixture.team_a.name}
      teamBName={fixture.team_b.name}
      intervalsPresent={intervalsPresent}
    />,
  ).container;
}

describe("EpistemicMapUncertainty — dev_artifact (intervals present)", () => {
  it("renders whisker titles and every backing count", () => {
    // 9101 has 3 maps (Lotus 14, Split 9, Sunset 5); Lotus and Split carry
    // intervals, Sunset's are null.
    expect(DEV_FIXTURE.overall.per_map.length).toBe(3);
    const container = renderSection(DEV_FIXTURE, DEV.intervals_present);

    // 2 maps x 4 categories of interval whiskers; Sunset contributes none.
    const intervalTitles = titles(container).filter((title) =>
      title.startsWith("range "),
    );
    expect(intervalTitles.length).toBe(8);
    expect(intervalTitles).toContain("range 37–63%");
    // Each whisker is 3 line elements (main span + 2 caps); the OT hatch
    // stripes are the `<line>`s carrying `stroke-opacity`.
    const whiskerLines = Array.from(container.querySelectorAll("line")).filter(
      (line) =>
        line.getAttribute("stroke-opacity") === null &&
        !line.hasAttribute("data-segment-separator"),
    );
    expect(whiskerLines.length).toBe(24);

    // Every map's name and backing count is visible text.
    const text = container.textContent ?? "";
    expect(text).toContain("Lotus");
    expect(text).toContain("14 prior maps");
    expect(text).toContain("Split");
    expect(text).toContain("9 prior maps");
    expect(text).toContain("Sunset");
    expect(text).toContain("5 prior maps");

    // One four-way bar per map, each keeping its own <title> fallback.
    expect(container.querySelectorAll("svg").length).toBe(3);
    expect(
      titles(container).filter((title) =>
        title.startsWith("Four-way outcome distribution"),
      ).length,
    ).toBe(3);

    // intervalsPresent is true, so no absence note.
    expect(text).not.toContain(INTERVALS_ABSENT_NOTE);
  });
});

describe("EpistemicMapUncertainty — edge_intervals_absent", () => {
  it("drops the whisker layer but keeps every backing count and the note", () => {
    expect(ABSENT.intervals_present).toBe(false);
    const container = renderSection(ABSENT.fixtures[0], ABSENT.intervals_present);

    // No whisker line glyphs at all. The only other <line> elements are the
    // OT hatch pattern's decorative stripes, which carry `stroke-opacity`.
    const whiskerLines = Array.from(container.querySelectorAll("line")).filter(
      (line) =>
        line.getAttribute("stroke-opacity") === null &&
        !line.hasAttribute("data-segment-separator"),
    );
    expect(whiskerLines.length).toBe(0);
    expect(
      titles(container).filter((title) => title.startsWith("range ")),
    ).toEqual([]);

    // The backing counts (11, 7, 4) are still visible, so the view shows
    // counts alone rather than an empty slot.
    const text = container.textContent ?? "";
    expect(text).toContain("11 prior maps");
    expect(text).toContain("7 prior maps");
    expect(text).toContain("4 prior maps");

    // ... and the absence of intervals is stated explicitly, not implied.
    expect(text).toContain(INTERVALS_ABSENT_NOTE);

    // The bars themselves still render (3 maps x 1 svg).
    expect(container.querySelectorAll("svg").length).toBe(3);
  });
});

describe("EpistemicMapUncertainty — edge_zero_backing", () => {
  it("states 0 explicitly and still draws four proportionate segments", () => {
    const fixture = ZERO_BACKING.fixtures[0];
    expect(
      fixture.overall.per_map.map((map) => map.n_games_backing),
    ).toEqual([0, 0, 0]);
    const container = renderSection(fixture, ZERO_BACKING.intervals_present);

    // "0 prior maps" is rendered once per map — never blank, never omitted.
    const zeroLabels = (container.textContent ?? "").match(/0 prior maps/g);
    expect(zeroLabels?.length).toBe(3);

    // 4 base rects per bar (the OT segments add 2 hatch overlay rects each,
    // which carry a `fill="url(#…)"` attribute; base fills use style).
    const allRects = Array.from(container.querySelectorAll("rect"));
    const baseRects = allRects.filter(
      (rect) => rect.getAttribute("fill") === null,
    );
    expect(baseRects.length).toBe(12);

    // Segment widths are strictly proportional to the wire probabilities.
    for (let bar = 0; bar < fixture.overall.per_map.length; bar += 1) {
      const widths = [0, 1, 2, 3].map((i) =>
        Number(baseRects[bar * 4 + i].getAttribute("width")),
      );
      const total = widths.reduce((sum, width) => sum + width, 0);
      const probabilities = fixture.overall.per_map[bar].probabilities;
      widths.forEach((width, i) => {
        expect(width / total).toBeCloseTo(probabilities[i], 3);
      });
    }

    // Zero backing means no intervals were computed here either.
    expect(
      titles(container).filter((title) => title.startsWith("range ")),
    ).toEqual([]);
  });
});

describe("EpistemicMapUncertainty — P46 visible ranges and plain copy", () => {
  // The new plain-language label replaces the old jargon label.
  it("shows the new label and not the old one", () => {
    const container = renderSection(DEV_FIXTURE, true);
    const text = container.textContent ?? "";
    expect(text).toContain("How sure the model is, by map");
    expect(text).not.toContain("Epistemic uncertainty by map");
  });

  // Caption and absence note are mutually exclusive switches.
  it("swaps the caption for the absence note with intervalsPresent", () => {
    const present = renderSection(DEV_FIXTURE, true);
    const presentText = present.textContent ?? "";
    expect(presentText).toContain(MAP_RANGES_CAPTION);
    expect(presentText).not.toContain(INTERVALS_ABSENT_NOTE);

    const absent = renderSection(ABSENT.fixtures[0], false);
    const absentText = absent.textContent ?? "";
    expect(absentText).not.toContain(MAP_RANGES_CAPTION);
    expect(absentText).toContain(INTERVALS_ABSENT_NOTE);
  });

  // Dev fixture: Lotus + Split carry 4 ranges each (8), 3 maps x 4 items.
  it("renders visible ranges for the maps that have intervals", () => {
    const container = renderSection(DEV_FIXTURE, true);
    expect(container.querySelectorAll("[data-outcome-range]").length).toBe(8);
    expect(container.querySelectorAll("[data-map-outcome]").length).toBe(12);
    const text = container.textContent ?? "";
    expect(text).toContain("50% (37–63%)");
    expect(text).toContain("38% (25–50%)");
  });

  // Absent fixture: no ranges, but the four outcome items still render.
  it("renders zero ranges and all outcome items when intervals are absent", () => {
    const container = renderSection(ABSENT.fixtures[0], false);
    expect(container.querySelectorAll("[data-outcome-range]").length).toBe(0);
    expect(container.querySelectorAll("[data-map-outcome]").length).toBe(12);
  });

  // D5 distinctness: per-map copy never uses the veto word "spread".
  it("contains no 'spread' anywhere in the section text", () => {
    const container = renderSection(DEV_FIXTURE, true);
    expect(container.textContent ?? "").not.toContain("spread");
  });
});
