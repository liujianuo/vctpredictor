// @vitest-environment happy-dom
// FourWayDistributionBar.test.tsx — P10 DOM tests (plan checklist #6).
//
// Environment note (recorded deviation): the repo's vitest.config.ts
// documents that jsdom cannot boot inside vitest workers on this repo's
// slow WSL/drvfs filesystem ("Timeout waiting for worker to respond" — a
// worker cannot report ready while still importing jsdom; observed with
// forks AND threads pools). jsdom's full import measures ~104s here
// against vitest's hardcoded 60s worker-start budget, so no jsdom test
// could ever pass on this machine. The P9 test suite was non-DOM and
// never exercised the documented `@vitest-environment jsdom` opt-in; this
// milestone is the first to need a DOM. The four P10 DOM test files
// therefore opt in with `// @vitest-environment happy-dom` instead — the
// same per-file docblock mechanism, with a DOM implementation that boots
// in ~30s. happy-dom supports the structural query surface these tests
// use (querySelector/All, getAttribute, textContent); the plan's
// structural-assertion strategy is unchanged.
//
// Assertions are structural and numeric (segment widths/x positions as
// fractions of the viewBox width, element counts, <title> text), never
// pixel snapshots — consistent with tokens.test.ts's text/structure-only
// style. Test data is read from the committed P7b fixture corpus via a
// relative path from web/ up to the repo root (same pattern loadArtifact
// uses for the schema), never hand-copied or re-derived.

import { readFileSync } from "node:fs";
import path from "node:path";

import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render } from "@testing-library/react";

import { FourWayDistributionBar } from "./FourWayDistributionBar";

// --- fixture reading helpers (non-test helpers: full docstrings) ---------

/** One played map's wire record, narrowed to the fields these tests read. */
interface JsonPerMap {
  map_name: string;
  n_games_backing: number;
  probabilities: number[];
  interval_low: number[] | null;
  interval_high: number[] | null;
}

/** The overall result record, narrowed to the fields these tests read. */
interface JsonOverall {
  per_map: JsonPerMap[];
}

/** A fixture record, narrowed to the fields these tests read. */
interface JsonFixture {
  overall: JsonOverall;
}

/** The artifact root, narrowed to the fields these tests read. */
interface JsonArtifact {
  fixtures: JsonFixture[];
}

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from).
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact, typed to the narrow subset of fields these
 *   tests read (values come from the committed file — never hand-copied).
 * @throws Propagates the fs error when the fixture is missing/unreadable,
 *   and any JSON.parse error on malformed content — a broken fixture must
 *   fail these tests loudly.
 */
function readFixture(fileName: string): JsonArtifact {
  const fixturePath = path.join(
    process.cwd(),
    "..",
    "tests",
    "fixtures",
    "presentation",
    fileName,
  );
  return JSON.parse(readFileSync(fixturePath, "utf8")) as JsonArtifact;
}

/**
 * Narrows a wire `number[]` probability vector to the length-4 tuple the
 * four-way bar's props require, throwing on any other length.
 *
 * @param vector - A length-4 probability vector (e.g. a fixture per-map
 *   `probabilities` array in OUTCOME_LABELS order).
 * @returns The same four values as a fixed-length tuple.
 * @throws Error — when the vector is not length 4 (the four-way encoding
 *   only exists for 4-outcome map distributions).
 */
function asFour(vector: number[]): [number, number, number, number] {
  if (vector.length !== 4) {
    throw new Error(`expected a length-4 vector, got ${vector.length}`);
  }
  return [vector[0], vector[1], vector[2], vector[3]];
}

/**
 * Narrows a nullable wire interval vector to the four-way bar's tuple-or-
 * null prop type.
 *
 * @param vector - `PerMap.interval_low`/`interval_high`: null when not
 *   computed, otherwise a length-4 vector.
 * @returns The tuple form, or null unchanged.
 * @throws Error — via `asFour` when the vector is non-null but not length
 *   4.
 */
function asFourOrNull(
  vector: number[] | null,
): [number, number, number, number] | null {
  return vector === null ? null : asFour(vector);
}

const DEV = readFixture("dev_artifact.json");
const EDGE_INTERVALS_ABSENT = readFixture("edge_intervals_absent.json");
const EDGE_UNANIMOUS = readFixture("edge_unanimous_favourite.json");
const EDGE_ZERO_BACKING = readFixture("edge_zero_backing.json");

afterEach(() => {
  cleanup();
});

describe("FourWayDistributionBar — synthetic values", () => {
  // Uniform quarters: every segment is 80 viewBox units wide (0.25 × 320),
  // so x offsets and widths are exact and easy to reason about.
  it("renders four segments in fixed index order at proportional widths", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={[0.25, 0.25, 0.25, 0.25]}
      />,
    );
    const svg = container.querySelector("svg");
    expect(svg?.getAttribute("viewBox")).toBe("0 0 320 26");
    // One <g> per segment, in input index order (never sorted).
    const groups = container.querySelectorAll("g");
    expect(groups.length).toBe(4);
    // The first child rect of each group is the base segment rect.
    const baseRects = [...groups].map((g) => g.querySelector("rect"));
    expect(baseRects[0]?.getAttribute("x")).toBe("0");
    expect(baseRects[0]?.getAttribute("width")).toBe("80");
    expect(baseRects[1]?.getAttribute("x")).toBe("80");
    expect(baseRects[1]?.getAttribute("width")).toBe("80");
    expect(baseRects[2]?.getAttribute("x")).toBe("160");
    expect(baseRects[3]?.getAttribute("x")).toBe("240");
    expect(baseRects[3]?.getAttribute("width")).toBe("80");
    // Base fills use the per-record team variables (never fixed tokens).
    expect(baseRects[0]?.getAttribute("style")).toContain("--vct-team-a");
    expect(baseRects[1]?.getAttribute("style")).toContain("--vct-team-a");
    expect(baseRects[2]?.getAttribute("style")).toContain("--vct-team-b");
    expect(baseRects[3]?.getAttribute("style")).toContain("--vct-team-b");
    expect(container.innerHTML).not.toContain("--vct-color-team-");
    // Three interior separators for four positive segments.
    expect(
      container.querySelectorAll("[data-segment-separator]"),
    ).toHaveLength(3);
    // Every visible label is text-ink glyphs outlined by a surface halo
    // (paint-order: stroke); no <text> fill or stroke references a team
    // variable.
    const labels = Array.from(container.querySelectorAll("text"));
    expect(labels.length).toBeGreaterThan(0);
    for (const text of labels) {
      const style = text.getAttribute("style") ?? "";
      expect(style).toContain("var(--vct-color-text)");
      expect(style).toContain("var(--vct-color-surface)");
      expect(style).not.toContain("--vct-team");
      expect(text.getAttribute("paint-order")).toBe("stroke");
      expect(text.getAttribute("stroke-linejoin")).toBe("round");
      expect(Number(text.getAttribute("stroke-width"))).toBeGreaterThan(0);
    }
  });

  // Zero-width interior segments collapse to fewer separators: only the
  // 0→1 boundary at startFraction 0.5 separates two positive segments.
  it("draws a separator only where adjacent positive segments meet", () => {
    const { container } = render(
      <FourWayDistributionBar probabilities={[0.5, 0, 0, 0.5]} />,
    );
    const separators = container.querySelectorAll("[data-segment-separator]");
    expect(separators).toHaveLength(1);
    expect(separators[0].getAttribute("x1")).toBe("160");
    expect(separators[0].getAttribute("y1")).toBe("6");
    expect(separators[0].getAttribute("y2")).toBe("18");
    expect(separators[0].getAttribute("style")).toContain(
      "--vct-color-surface",
    );
    expect(separators[0].getAttribute("pointer-events")).toBe("none");
  });

  // The OT segments (indexes 1 and 2) carry the hatch overlay rect, the
  // regulation segments do not — the texture IS the overtime channel.
  it("overlays the SVG-native hatch on exactly the two OT segments", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={[0.25, 0.25, 0.25, 0.25]}
      />,
    );
    const pattern = container.querySelector("defs pattern");
    const patternId = pattern?.getAttribute("id");
    // Per-instance useId()-scoped id, never a hard-coded shared string.
    expect(patternId).toMatch(/^vct-ot-/);
    const overlayRects = container.querySelectorAll(
      'rect[fill^="url(#"]',
    );
    expect(overlayRects.length).toBe(2);
    for (const rect of Array.from(overlayRects)) {
      expect(rect.getAttribute("fill")).toBe(`url(#${patternId})`);
    }
  });

  // tokens.md: colour + texture alone is single-channel; the label must
  // exist at the point of use — visible text when room allows, and always
  // a <title> with the literal percentage.
  it("renders visible A/OT/OT/B labels and per-segment percentage titles", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={[0.25, 0.25, 0.25, 0.25]}
      />,
    );
    // Quarters are 80 units wide: every segment fits its visible label.
    const visible = [...container.querySelectorAll("text")].map(
      (t) => t.textContent,
    );
    expect(visible).toEqual(["A", "OT", "OT", "B"]);
    // Segment <title>s carry side + regulation/overtime + literal pct.
    const titles = [...container.querySelectorAll("svg > g title")].map(
      (t) => t.textContent,
    );
    expect(titles).toEqual([
      "A regulation 25%",
      "A overtime 25%",
      "B overtime 25%",
      "B regulation 25%",
    ]);
  });

  // The root <title> is the unconditional percentage channel, present even
  // when a segment is too thin for visible text.
  it("exposes the full percentage breakdown on the svg root title", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={[0.7, 0.1, 0.1, 0.1]}
      />,
    );
    const rootTitle = container.querySelector("svg > title");
    expect(rootTitle?.textContent).toContain(
      "A regulation 70%, A overtime 10%, B overtime 10%, B regulation 10%",
    );
  });

  it("accepts custom team labels for the visible text and titles", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={[0.5, 0.125, 0.125, 0.25]}
        teamALabel="Side A"
        teamBLabel="Side B"
      />,
    );
    const visible = [...container.querySelectorAll("text")].map(
      (t) => t.textContent,
    );
    expect(visible).toEqual(["Side A", "OT", "OT", "Side B"]);
    const rootTitle = container.querySelector("svg > title");
    expect(rootTitle?.textContent).toContain("Side A regulation 50%");
    expect(rootTitle?.textContent).toContain("Side B regulation 25%");
  });
});

describe("FourWayDistributionBar — real dev_artifact values (Lotus)", () => {
  // fixture 9101 per_map[0]: Lotus probabilities [0.5, 0.125, 0.125,
  // 0.25], intervals [0.375..0.625, 0..0.25, 0..0.25, 0.125..0.375].
  // Real values straight from the committed file — not invented numbers.
  const lotus = DEV.fixtures[0].overall.per_map[0];

  it("lays out the real four segment widths and x offsets", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={asFour(lotus.probabilities)}
      />,
    );
    const groups = container.querySelectorAll("g");
    const baseRects = [...groups].map((g) => g.querySelector("rect"));
    expect(baseRects.map((r) => r?.getAttribute("x"))).toEqual([
      "0",
      "160",
      "200",
      "240",
    ]);
    expect(baseRects.map((r) => r?.getAttribute("width"))).toEqual([
      "160",
      "40",
      "40",
      "80",
    ]);
    // OT slices at 40/320 = 12.5% of the bar each — the small segments
    // §7.2 says need a treatment that survives at ten-item-list sizes.
    expect(baseRects[1]?.getAttribute("width")).toBe("40");
    expect(baseRects[2]?.getAttribute("width")).toBe("40");
  });

  // Interval whiskers: one I-beam per slice, centred on the slice centre,
  // extent = interval width in axis units (real Lotus values).
  it("draws four interval whiskers spanning the real interval widths", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={asFour(lotus.probabilities)}
        intervalLow={asFourOrNull(lotus.interval_low)}
        intervalHigh={asFourOrNull(lotus.interval_high)}
      />,
    );
    const outsideDefs = (line: Element): boolean =>
      line.closest("defs") === null;
    // Main whisker lines are horizontal (y1 === y2) and outside <defs>;
    // the single hatch line lives inside <defs> and is diagonal.
    const mainLines = [...container.querySelectorAll("line")].filter(
      (l) =>
        outsideDefs(l) &&
        !l.hasAttribute("data-segment-separator") &&
        l.getAttribute("y1") === l.getAttribute("y2"),
    );
    expect(mainLines.length).toBe(4);
    const spans = mainLines.map((l) => [
      l.getAttribute("x1"),
      l.getAttribute("x2"),
      l.getAttribute("y1"),
    ]);
    // Lotus intervals are exactly symmetric around each slice centre:
    // [40,120], [140,220], [180,260], [240,320] at y = 22.
    expect(spans).toEqual([
      ["40", "120", "22"],
      ["140", "220", "22"],
      ["180", "260", "22"],
      ["240", "320", "22"],
    ]);
    // Perpendicular caps: two per whisker (8 total).
    const caps = [...container.querySelectorAll("line")].filter(
      (l) =>
        outsideDefs(l) &&
        !l.hasAttribute("data-segment-separator") &&
        l.getAttribute("x1") === l.getAttribute("x2"),
    );
    expect(caps.length).toBe(8);
  });

  // Whisker titles are the §9 numeric fallback ("interval 0.38–0.63").
  it("exposes whisker interval values via title fallbacks", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={asFour(lotus.probabilities)}
        intervalLow={asFourOrNull(lotus.interval_low)}
        intervalHigh={asFourOrNull(lotus.interval_high)}
      />,
    );
    const titles = [...container.querySelectorAll("title")].map(
      (t) => t.textContent,
    );
    expect(titles).toEqual(
      expect.arrayContaining([
        "A regulation 50%",
        "A overtime 13%",
        "B overtime 13%",
        "B regulation 25%",
        "interval 0.38–0.63",
        "interval 0.00–0.25",
        "interval 0.13–0.38",
      ]),
    );
  });
});

describe("FourWayDistributionBar — edge cases", () => {
  // Nullable means "not computed", never zero: null interval vectors must
  // render no whiskers at all (dedicated null/absent path per plan #6).
  it("renders no whiskers when the interval vectors are null", () => {
    // edge_intervals_absent fixture: per-map intervals are null.
    const map = EDGE_INTERVALS_ABSENT.fixtures[0].overall.per_map[0];
    expect(map.interval_low).toBeNull();
    const { container } = render(
      <FourWayDistributionBar
        probabilities={asFour(map.probabilities)}
        intervalLow={asFourOrNull(map.interval_low)}
        intervalHigh={asFourOrNull(map.interval_high)}
      />,
    );
    // Only the <defs> hatch line plus interior segment separators exist —
    // no whisker lines at all.
    const linesOutsideDefs = [...container.querySelectorAll("line")].filter(
      (l) =>
        l.closest("defs") === null &&
        !l.hasAttribute("data-segment-separator"),
    );
    expect(linesOutsideDefs.length).toBe(0);
    // The four segments themselves are unaffected.
    expect(container.querySelectorAll("g").length).toBe(4);
  });

  // Decision D / §6: vectors are consumed positionally and never
  // re-sorted. A deliberately non-monotonic vector must render with the
  // largest mass still in index position 1, not sorted to the front.
  it("preserves input index order for a non-monotonic vector (no sorting)", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={[0.05, 0.55, 0.3, 0.1]}
      />,
    );
    const groups = container.querySelectorAll("g");
    const baseRects = [...groups].map((g) => g.querySelector("rect"));
    // [A-reg 0.05, A-OT 0.55, B-OT 0.3, B-reg 0.1] — a sort-by-value
    // render would put the 0.55 slice first; index order keeps it second.
    expect(baseRects.map((r) => r?.getAttribute("x"))).toEqual([
      "0",
      "16",
      "192",
      "288",
    ]);
    expect(baseRects.map((r) => r?.getAttribute("width"))).toEqual([
      "16",
      "176",
      "96",
      "32",
    ]);
  });

  // edge_unanimous_favourite fixture: the four-way bar at a lopsided but
  // non-degenerate distribution must still render four distinguishable
  // segments (all widths > 0, OT slices hatched).
  it("renders four distinguishable segments from the unanimous-favourite fixture", () => {
    const map = EDGE_UNANIMOUS.fixtures[0].overall.per_map[0];
    const { container } = render(
      <FourWayDistributionBar
        probabilities={asFour(map.probabilities)}
      />,
    );
    const groups = container.querySelectorAll("g");
    expect(groups.length).toBe(4);
    const widths = [...groups].map((g) =>
      Number(g.querySelector("rect")?.getAttribute("width")),
    );
    expect(widths.every((w) => w > 0)).toBe(true);
    // Both OT segments carry the hatch overlay; both regulation segments
    // are flat (single rect, no url fill).
    expect(
      container.querySelectorAll('rect[fill^="url(#"]').length,
    ).toBe(2);
  });

  // Finding-1 regression (review finding 1): a wide interval on a
  // low-probability segment near a bar edge must stay centred on that
  // segment's TRUE midpoint with its full honest extent — the whisker is
  // never re-centred by a clamp and never truncated. The review's numeric
  // example: segment 0 (startFraction 0, fraction 0.05 → centre 8 on the
  // 320-unit axis) with interval [0.05, 0.95] must span [−136, 152]
  // (half-span (0.95−0.05)/2 × 320 = 144 around x = 8) — NOT the old
  // clamp-shifted [−68, 220] centred at x = 76.
  it("keeps a left-edge wide-interval whisker centred on its slice", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={[0.05, 0.35, 0.35, 0.25]}
        intervalLow={[0.05, 0.3, 0.3, 0.2]}
        intervalHigh={[0.95, 0.4, 0.4, 0.3]}
      />,
    );
    // Segment 0 sits at x [0, 16], centred on x = 8 ((0 + 0.05/2) × 320).
    const firstRect = container.querySelector("g rect");
    expect(firstRect?.getAttribute("x")).toBe("0");
    expect(firstRect?.getAttribute("width")).toBe("16");
    // Locate segment 0's whisker group by its <title> interval text.
    const seg0WhiskerTitle = [...container.querySelectorAll("title")].find(
      (t) => t.textContent === "interval 0.05–0.95",
    );
    expect(seg0WhiskerTitle).toBeDefined();
    const whiskerGroup = seg0WhiskerTitle?.closest("g");
    expect(whiskerGroup).not.toBeNull();
    const main = [...(whiskerGroup?.querySelectorAll("line") ?? [])].find(
      (l) => l.getAttribute("y1") === l.getAttribute("y2"),
    );
    // Honest extent centred on the true slice centre x = 8: x1 = 8 − 144
    // = −136, x2 = 8 + 144 = 152 (runs off the left viewBox edge — the
    // interval is that wide; clipping is the SVG boundary's job).
    expect(main?.getAttribute("x1")).toBe("-136");
    expect(main?.getAttribute("x2")).toBe("152");
  });

  // Mirror of the left-edge regression at the RIGHT edge: segment 3
  // (B regulation, fraction 0.05 → x [304, 320], centre 312) with a wide
  // interval must span [168, 456] — centred on 312, honest past the right
  // edge — NOT the clamp-shifted [100, 388] centred at 244.
  it("keeps a right-edge wide-interval whisker centred on its slice", () => {
    const { container } = render(
      <FourWayDistributionBar
        probabilities={[0.25, 0.35, 0.35, 0.05]}
        intervalLow={[0.2, 0.3, 0.3, 0.05]}
        intervalHigh={[0.3, 0.4, 0.4, 0.95]}
      />,
    );
    const seg3WhiskerTitle = [...container.querySelectorAll("title")].find(
      (t) => t.textContent === "interval 0.05–0.95",
    );
    expect(seg3WhiskerTitle).toBeDefined();
    const whiskerGroup = seg3WhiskerTitle?.closest("g");
    const main = [...(whiskerGroup?.querySelectorAll("line") ?? [])].find(
      (l) => l.getAttribute("y1") === l.getAttribute("y2"),
    );
    // Centre 312 ± half-span 144 → [168, 456]; 456 > 320 shows the span
    // was NOT clamped (the old code clipped it back to 320).
    expect(main?.getAttribute("x1")).toBe("168");
    expect(main?.getAttribute("x2")).toBe("456");
  });

  // edge_zero_backing fixture (plan items 8/9): every map records
  // n_games_backing 0 and absent intervals. Display of the backing count
  // is out of scope for the bar itself (Tier C caption text, P12/P13b),
  // but the fixture's probabilities are an in-scope data-shape check —
  // each map's specific values (Split and Sunset are non-symmetric shapes
  // dev's Lotus does not cover) must still lay out four proportionate,
  // distinguishable segments.
  it("renders four proportionate segments from the zero-backing fixture", () => {
    const maps = EDGE_ZERO_BACKING.fixtures[0].overall.per_map;
    expect(maps.length).toBe(3);
    // The fixture's point is the zero-backing data shape (item 8): every
    // per-map record carries n_games_backing 0 and no interval vectors.
    for (const map of maps) {
      expect(map.n_games_backing).toBe(0);
      expect(map.interval_low).toBeNull();
      expect(map.interval_high).toBeNull();
    }
    const { container } = render(
      <div>
        {maps.map((map) => (
          <FourWayDistributionBar
            key={map.map_name}
            probabilities={asFour(map.probabilities)}
            intervalLow={asFourOrNull(map.interval_low)}
            intervalHigh={asFourOrNull(map.interval_high)}
          />
        ))}
      </div>,
    );
    const bars = [...container.querySelectorAll("svg")];
    expect(bars.length).toBe(3);
    bars.forEach((svg, mapIndex) => {
      const map = maps[mapIndex];
      const groups = svg.querySelectorAll("g");
      expect(groups.length).toBe(4);
      const widths = [...groups].map((g) =>
        Number(g.querySelector("rect")?.getAttribute("width")),
      );
      // Segment widths strictly track the fixture's own fractions × the
      // 320-unit viewBox (derived from the fixture values, never
      // hand-copied): e.g. Split [0.375, 0.125, 0.25, 0.25] → [120, 40,
      // 80, 80] and Sunset [0.45, 0.15, 0.2, 0.2] → [144, 48, 64, 64].
      const expectedWidths = map.probabilities.map((fraction) =>
        Math.round(fraction * 320),
      );
      expect(widths).toEqual(expectedWidths);
      // Distinguishable: every segment has positive mass and the two OT
      // segments carry the hatch overlay.
      expect(widths.every((w) => w > 0)).toBe(true);
      expect(svg.querySelectorAll('rect[fill^="url(#"]').length).toBe(2);
    });
  });
});
