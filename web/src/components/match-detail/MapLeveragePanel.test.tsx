// @vitest-environment happy-dom
// MapLeveragePanel.test.tsx — P14 DOM tests for the Tier B map-leverage
// panel (plan item 6).
//
// Environment note: happy-dom per vitest.config.ts. Assertions are
// structural/textual. Fixture values are read from the committed P7b corpus.
//
// What the fixture cases pin:
//   (a) edge_low_coverage — big swings that all flip the within-map
//       favourite: coverage line, wire-order rows, per-row flip copy, no
//       little-effect note;
//   (b) edge_intervals_absent — the only corpus case where every |swing| is
//       below the provisional threshold: little-effect note present AND the
//       table still rendered (the small numbers are the evidence);
//   (c) edge_unanimous_favourite — many small rows, none flipping: no note,
//       no flip copy, inline "2 of 10 vetos" backing;
//   (d) dev_artifact — multiple fixtures, three vetos: coverage + backing;
//   (e) synthetic empty map_leverage — the designed empty state;
//   (f) synthetic empty top_vetos — the zero-coverage copy (review 073
//       finding 2) plus the one-per-table marker shape key (finding 1).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact, Fixture } from "@/data/loadArtifact";

import {
  LITTLE_EFFECT_NOTE,
  LEVERAGE_MEANINGFUL_SWING,
  NO_COVERAGE_SENTENCE,
  NO_LEVERAGE_NOTE,
  TABLE_CAPTION,
  coverageSentence,
  formatSwingPoints,
  hasMeaningfulLeverage,
  MapLeveragePanel,
} from "./MapLeveragePanel";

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

const LOW = readArtifact("edge_low_coverage.json");
const LOW_FIXTURE = LOW.fixtures[0];
const ABSENT = readArtifact("edge_intervals_absent.json");
const ABSENT_FIXTURE = ABSENT.fixtures[0];
const UNANIMOUS = readArtifact("edge_unanimous_favourite.json");
const UNANIMOUS_FIXTURE = UNANIMOUS.fixtures[0];
const DEV = readArtifact("dev_artifact.json");
const DEV_FIXTURE = DEV.fixtures[0];

/**
 * Renders the panel for one fixture.
 *
 * @param fixture - The fixture whose `map_leverage` is displayed.
 * @returns The rendered container from `@testing-library/react`.
 * @throws Nothing — the panel and all its helpers are total over the wire
 *   types.
 */
function renderPanel(fixture: Fixture) {
  return render(<MapLeveragePanel fixture={fixture} />).container;
}

/**
 * Reads the map names from the table's row headers, i.e. the rendered row
 * order. An empty array means no table rows rendered.
 *
 * @param container - A container rendered by `renderPanel`.
 * @returns The `th[scope="row"]` texts in DOM order (the wire order).
 * @throws Nothing.
 */
function rowMaps(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll('th[scope="row"]')).map(
    (header) => header.textContent ?? "",
  );
}

describe("MapLeveragePanel — edge_low_coverage (meaningful swings)", () => {
  it("shows coverage adjacent to a wire-order table with flip copy", () => {
    expect(LOW_FIXTURE.top_vetos.length).toBe(2);
    const container = renderPanel(LOW_FIXTURE);
    const text = container.textContent ?? "";

    // Coverage line, plain and adjacent (above the table in DOM order).
    expect(text).toContain(
      "These 2 vetos cover 16% of all possible veto sequences.",
    );
    expect(text.indexOf("These 2 vetos cover")).toBeLessThan(
      text.indexOf(TABLE_CAPTION),
    );

    // Wire order is the ranking: never re-sorted on the frontend.
    expect(rowMaps(container)).toEqual([
      "Lotus",
      "Split",
      "Sunset",
      "Bind",
      "Haven",
      "Pearl",
    ]);

    // Per-row within-map flip copy (Lotus: Team A if played, Team B if
    // not), never "flips the overall favourite".
    expect(text).toContain(
      "Favourite changes: Team A if played, Team B if not",
    );
    expect(text).toContain(
      "Favourite changes: Team B if played, Team A if not",
    );

    // Signed whole points from team A's perspective, U+2212 for negatives.
    const firstRow = container.querySelectorAll('tbody tr')[0];
    const lastRow = container.querySelectorAll('tbody tr')[3];
    expect(firstRow.textContent).toContain("+30 pts");
    expect(lastRow.textContent).toContain("−30 pts");

    // Real swings, so the little-effect note must not appear.
    expect(text).not.toContain(LITTLE_EFFECT_NOTE);
  });
});

describe("MapLeveragePanel — edge_intervals_absent (little effect)", () => {
  it("says so plainly and still renders the table", () => {
    expect(hasMeaningfulLeverage(ABSENT_FIXTURE.map_leverage)).toBe(false);
    const container = renderPanel(ABSENT_FIXTURE);
    const text = container.textContent ?? "";

    expect(text).toContain(LITTLE_EFFECT_NOTE);
    // The small numbers ARE the evidence, so the table stays.
    expect(container.querySelectorAll("table").length).toBe(1);
    expect(rowMaps(container).length).toBe(6);

    // Nothing flips the within-map favourite in this fixture.
    expect(text.match(/No change/g)?.length).toBe(6);
    expect(text).not.toContain("Favourite changes:");
  });
});

describe("MapLeveragePanel — edge_unanimous_favourite", () => {
  it("renders 15 rows with inline backing and no little-effect note", () => {
    expect(UNANIMOUS_FIXTURE.map_leverage.length).toBe(15);
    const container = renderPanel(UNANIMOUS_FIXTURE);
    const text = container.textContent ?? "";

    const maps = rowMaps(container);
    expect(maps.length).toBe(15);
    expect(maps[0]).toBe("Sunset");

    expect(text).not.toContain(LITTLE_EFFECT_NOTE);
    expect(text).not.toContain("Favourite changes:");
    // Visible, never tooltipped: the backing count is inline text.
    expect(text).toContain("2 of 10 vetos");
  });
});

describe("MapLeveragePanel — dev_artifact", () => {
  it("renders wire order, inline backing and the coverage line", () => {
    const container = renderPanel(DEV_FIXTURE);
    const text = container.textContent ?? "";

    expect(rowMaps(container)[0]).toBe("Ascent");
    expect(text).toContain("1 of 3 vetos");
    expect(text).toContain(
      "These 3 vetos cover 77% of all possible veto sequences.",
    );
  });
});

describe("MapLeveragePanel — synthetic empty map_leverage", () => {
  it("states the empty state and still shows the coverage line", () => {
    // structuredClone: the shared corpus object must never be mutated.
    const fixture = structuredClone(ABSENT_FIXTURE);
    fixture.map_leverage = [];
    const container = renderPanel(fixture);
    const text = container.textContent ?? "";

    expect(text).toContain(NO_LEVERAGE_NOTE);
    expect(container.querySelectorAll("table").length).toBe(0);
    expect(text).toContain(
      "These 2 vetos cover 85% of all possible veto sequences.",
    );
  });
});

describe("MapLeveragePanel — synthetic empty top_vetos", () => {
  it("states that no vetos are listed instead of claiming coverage", () => {
    // structuredClone: the shared corpus object must never be mutated.
    const fixture = structuredClone(LOW_FIXTURE);
    fixture.top_vetos = [];
    fixture.map_leverage = [];
    fixture.coverage_mass = 0;
    const container = renderPanel(fixture);
    const text = container.textContent ?? "";

    // Review 073 finding 2: "These 0 vetos cover under 1%" claimed
    // coverage that does not exist.
    expect(text).toContain(NO_COVERAGE_SENTENCE);
    expect(text).not.toContain("These 0 vetos");
    expect(text).not.toContain("under 1%");
    expect(text).toContain(NO_LEVERAGE_NOTE);
    expect(container.querySelectorAll("table").length).toBe(0);
  });
});

describe("MapLeveragePanel — marker shape key", () => {
  it("renders the shape key exactly once, with both shapes named", () => {
    const container = renderPanel(LOW_FIXTURE);

    // Review 073 finding 1: one legend per table, not one per row.
    const groups = container.querySelectorAll("[data-shape-key-group]");
    expect(groups).toHaveLength(1);
    const group = groups[0];
    const played = group.querySelector('[data-shape-key="played"]');
    const notPlayed = group.querySelector(
      '[data-shape-key="not-played"]',
    );
    expect(played?.querySelector("circle")).not.toBeNull();
    expect(played?.textContent).toContain("If played");
    expect(notPlayed?.querySelector("rect")).not.toBeNull();
    expect(notPlayed?.textContent).toContain("If not played");

    // Six glyph rows, but the words appear only in the key.
    expect(container.querySelectorAll("tbody tr").length).toBe(6);
    expect((container.textContent ?? "").match(/If played/g)).toHaveLength(
      1,
    );
    expect(
      (container.textContent ?? "").match(/If not played/g),
    ).toHaveLength(1);
  });
});

describe("MapLeveragePanel — semantics and copy constraints", () => {
  it("uses one caption paragraph outside the region, five column " +
    "headers and a row header per map", () => {
    const container = renderPanel(LOW_FIXTURE);
    // P47: no <caption> (it is as wide as the table and was clipped at
    // 390px); one visible paragraph above the scroll region names the
    // table through aria-labelledby.
    expect(container.querySelectorAll("caption").length).toBe(0);
    const captionParagraphs = Array.from(
      container.querySelectorAll("*"),
    ).filter((element) => element.textContent === TABLE_CAPTION);
    expect(captionParagraphs).toHaveLength(1);
    const captionParagraph = captionParagraphs[0];
    const region = container.querySelector('[role="region"]');
    expect(region).not.toBeNull();
    expect(region?.contains(captionParagraph)).toBe(false);
    expect(captionParagraph.id).not.toBe("");
    const table = container.querySelector("table");
    expect(table?.getAttribute("aria-labelledby")).toBe(
      captionParagraph.id,
    );
    expect(container.querySelectorAll('th[scope="col"]').length).toBe(5);
    expect(container.querySelectorAll('th[scope="row"]').length).toBe(6);
  });

  it("marks the two team-A column headers with A side swatches", () => {
    const container = renderPanel(LOW_FIXTURE);
    const headers = Array.from(container.querySelectorAll("th"));
    const withSwatch = headers.filter(
      (th) => th.querySelector('[data-side-swatch="a"]') !== null,
    );
    expect(withSwatch).toHaveLength(2);
    for (const th of withSwatch) {
      expect(th.textContent).toContain(LOW_FIXTURE.team_a.name);
    }
  });

  it("renders no rank numbers and spends no accent colour", () => {
    const container = renderPanel(LOW_FIXTURE);
    // §9: ranking is not a sequence — no "1." / "2" rank marker anywhere.
    const rankMarkers = Array.from(container.querySelectorAll("*")).filter(
      (element) => /^\d+\.?$/.test((element.textContent ?? "").trim()),
    );
    expect(rankMarkers).toEqual([]);
    expect(container.innerHTML).not.toContain("text-accent");
    expect(container.innerHTML).not.toContain("bg-accent");
  });

  it("never says a map favours a team (scenario-shaped copy)", () => {
    const containers = [
      renderPanel(LOW_FIXTURE),
      renderPanel(ABSENT_FIXTURE),
      renderPanel(UNANIMOUS_FIXTURE),
    ];
    for (const container of containers) {
      expect(/favou?rs/i.test(container.textContent ?? "")).toBe(false);
    }
  });
});

describe("MapLeveragePanel — helper units", () => {
  it("coverageSentence floors tiny coverage and states none", () => {
    expect(coverageSentence(1, 0.5)).toBe(
      "This veto covers 50% of all possible veto sequences.",
    );
    expect(coverageSentence(10, 0.004)).toBe(
      "These 10 vetos cover under 1% of all possible veto sequences.",
    );
    expect(coverageSentence(10, 0.005)).toBe(
      "These 10 vetos cover 1% of all possible veto sequences.",
    );
    expect(coverageSentence(10, 0.34)).toBe(
      "These 10 vetos cover 34% of all possible veto sequences.",
    );
    // Zero listed vetos: the "under 1%" floor would be a false claim.
    expect(coverageSentence(0, 0)).toBe(NO_COVERAGE_SENTENCE);
    expect(NO_COVERAGE_SENTENCE).toBe(
      "No likely vetos are listed for this match.",
    );
  });

  it("formatSwingPoints signs, rounds and never prints a negative zero", () => {
    expect(formatSwingPoints(-0.0049)).toBe("±0 pts");
    expect(formatSwingPoints(0.0049)).toBe("±0 pts");
    expect(formatSwingPoints(0.15436)).toBe("+15 pts");
    expect(formatSwingPoints(-0.264375)).toBe("−26 pts");
  });

  it("hasMeaningfulLeverage uses the provisional threshold exactly", () => {
    const row = structuredClone(LOW_FIXTURE.map_leverage[0]);
    expect(LEVERAGE_MEANINGFUL_SWING).toBe(0.05);

    expect(
      hasMeaningfulLeverage([
        { ...row, swing: 0.05, flips_favorite: false },
      ]),
    ).toBe(true);
    expect(
      hasMeaningfulLeverage([
        { ...row, swing: 0.0499, flips_favorite: false },
      ]),
    ).toBe(false);
    expect(
      hasMeaningfulLeverage([
        { ...row, swing: -0.05, flips_favorite: false },
      ]),
    ).toBe(true);
    // A flip is meaningful at any swing size.
    expect(
      hasMeaningfulLeverage([
        { ...row, swing: 0.001, flips_favorite: true },
      ]),
    ).toBe(true);
    expect(hasMeaningfulLeverage([])).toBe(false);
  });
});
