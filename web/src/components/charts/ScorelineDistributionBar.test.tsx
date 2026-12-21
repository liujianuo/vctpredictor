// @vitest-environment happy-dom
// ScorelineDistributionBar.test.tsx — P10/P41b DOM tests (plan checklist
// #6 and task 130 checklist 11).
//
// Environment note: same as FourWayDistributionBar.test.tsx — jsdom cannot
// boot inside vitest workers on this repo's WSL/drvfs filesystem (see that
// file's header and vitest.config.ts), so these DOM tests opt in with
// `// @vitest-environment happy-dom` instead. Structural assertions only,
// no pixel snapshots; fixture values read from the committed corpus.
//
// Geometry used by the assertions (viewBox units, H = 74):
//   - viewBox width  = n × SCORELINE_SLOT_WIDTH (36); 4 bars → 144.
//   - bar i centre x = (i + 0.5) × 36; bar width 22 → x = centre − 11.
//   - axisMax        = max(probabilities ∪ bandHigh) clamped to ≤ 1,
//                      fallback 1 when non-finite or ≤ 0.
//   - bar top y      = 60 − clamp(p, 0, axisMax)/axisMax × 48.
//   - band region y  = same mapping applied to bandLow/bandHigh.
//   - value label y  = min(barTop, bandTop) − 3 (rounded to 3 dp).
//   - tick label y   = 70.
//   - max rendered width = viewBoxWidth × 2 px.

import { readFileSync } from "node:fs";
import path from "node:path";

import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render } from "@testing-library/react";

import { ScorelineDistributionBar } from "./ScorelineDistributionBar";

/** The overall result record, narrowed to the fields these tests read. */
interface JsonOverall {
  series_probabilities: number[];
  veto_sensitivity: {
    unweighted_band_low: number[];
    unweighted_band_high: number[];
  };
}

/** A fixture record, narrowed to the fields these tests read. */
interface JsonFixture {
  scoreline_labels: string[];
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
 *   and any JSON.parse error on malformed content.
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
 * Picks one fixture by its position in the artifact, asserting the fixture
 * is a Bo3 (4 scorelines) or Bo5 (6 scorelines) so tests document which
 * wire shape they exercise.
 *
 * @param artifact - The parsed artifact.
 * @param index - Position in `fixtures`.
 * @returns The chosen fixture's read fields.
 * @throws Error — when the index is out of range (the committed corpus is
 *   four fixtures long; an index past the end fails loudly).
 */
function fixtureAt(artifact: JsonArtifact, index: number): JsonFixture {
  const fixture = artifact.fixtures[index];
  if (fixture === undefined) {
    throw new Error(`fixture index ${index} out of range`);
  }
  return fixture;
}

/**
 * Rounds a geometry value to three decimals, mirroring `roundSvg`.
 *
 * @param value - The unrounded value.
 * @returns The value rounded to the nearest 0.001.
 * @throws Nothing.
 */
function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

/**
 * Returns the tick-label `<text>` elements (those without the value-label
 * marker).
 *
 * @param container - The rendered chart container.
 * @returns The tick-label elements in DOM order.
 * @throws Nothing.
 */
function tickTexts(container: HTMLElement): Element[] {
  return Array.from(container.querySelectorAll("text")).filter(
    (text) => !text.hasAttribute("data-scoreline-value"),
  );
}

const DEV = readFixture("dev_artifact.json");

afterEach(() => {
  cleanup();
});

describe("ScorelineDistributionBar — synthetic values", () => {
  // Straightforward probabilities with exact arithmetic under the
  // max-normalised axis (axisMax = 0.5).
  it("renders one bar per probability with max-normalised heights", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.5, 0.3, 0.15, 0.05]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
      />,
    );
    const svg = container.querySelector("svg");
    expect(svg?.getAttribute("viewBox")).toBe("0 0 144 74");
    const rects = container.querySelectorAll("rect");
    expect(rects.length).toBe(4);
    const bars = Array.from(rects).map((r) => ({
      x: r.getAttribute("x"),
      y: r.getAttribute("y"),
      width: r.getAttribute("width"),
      height: r.getAttribute("height"),
    }));
    // x = (i + 0.5) × 36 − 11; y = 60 − (p / 0.5) × 48; height = 96p.
    expect(bars).toEqual([
      { x: "7", y: "12", width: "22", height: "48" },
      { x: "43", y: "31.2", width: "22", height: "28.8" },
      { x: "79", y: "45.6", width: "22", height: "14.4" },
      { x: "115", y: "55.2", width: "22", height: "4.8" },
    ]);
    // The tallest bar always reaches the full 48-unit bar height.
    const heights = bars.map((bar) => Number(bar.height));
    expect(Math.max(...heights)).toBe(48);
  });

  it("prints percentage value labels positionally and keeps tick labels", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.5, 0.3, 0.15, 0.05]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
      />,
    );
    const values = Array.from(
      container.querySelectorAll("[data-scoreline-value]"),
    ).map((t) => [
      t.textContent,
      t.getAttribute("x"),
      t.getAttribute("y"),
    ]);
    expect(values).toEqual([
      ["50%", "18", "9"],
      ["30%", "54", "28.2"],
      ["15%", "90", "42.6"],
      ["5%", "126", "52.2"],
    ]);
    const texts = tickTexts(container).map((t) => [
      t.textContent,
      t.getAttribute("x"),
      t.getAttribute("y"),
    ]);
    expect(texts).toEqual([
      ["2-0", "18", "70"],
      ["2-1", "54", "70"],
      ["1-2", "90", "70"],
      ["0-2", "126", "70"],
    ]);
  });

  // Without band arrays there must be no overlay regions and no titles.
  it("renders no band regions when band props are omitted", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.5, 0.3, 0.15, 0.05]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
      />,
    );
    expect(container.querySelectorAll("rect").length).toBe(4);
    expect(container.querySelectorAll("title").length).toBe(0);
    expect(container.querySelectorAll("line").length).toBe(0);
  });

  it("caps the rendered width at n × 36 × 2 px", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.5, 0.3, 0.15, 0.05]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
      />,
    );
    const svg = container.querySelector("svg") as SVGSVGElement;
    expect(svg.style.maxWidth).toBe("288px");

    cleanup();
    const six = render(
      <ScorelineDistributionBar
        probabilities={[0.1, 0.2, 0.3, 0.2, 0.1, 0.1]}
        labels={["3-0", "3-1", "3-2", "2-3", "1-3", "0-3"]}
      />,
    );
    const sixSvg = six.container.querySelector("svg") as SVGSVGElement;
    expect(sixSvg.style.maxWidth).toBe("432px");
  });

  it("keeps finite geometry for all-zero probabilities", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0, 0, 0, 0]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
      />,
    );
    const rects = Array.from(container.querySelectorAll("rect"));
    expect(rects.map((r) => r.getAttribute("y"))).toEqual([
      "60",
      "60",
      "60",
      "60",
    ]);
    expect(rects.map((r) => r.getAttribute("height"))).toEqual([
      "0",
      "0",
      "0",
      "0",
    ]);
    const values = Array.from(
      container.querySelectorAll("[data-scoreline-value]"),
    ).map((t) => t.textContent);
    expect(values).toEqual(["0%", "0%", "0%", "0%"]);
    expect(container.innerHTML).not.toContain("NaN");
    expect(container.innerHTML).not.toContain("Infinity");
  });
});

describe("ScorelineDistributionBar — real dev_artifact values (fixture 9101)", () => {
  // Bo3 fixture 9101: series [0.38, 0.17, 0.15, 0.3], labels 2-0..0-2,
  // veto-sensitivity bands [0.3, 0.2, 0.1, 0.0] / [0.5, 0.4, 0.3, 0.2].
  const fixture = fixtureAt(DEV, 0);

  it("lays out the real series probabilities as four bars", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={fixture.overall.series_probabilities}
        labels={fixture.scoreline_labels}
      />,
    );
    const bars = Array.from(container.querySelectorAll("rect")).map((r) => ({
      y: r.getAttribute("y"),
      height: r.getAttribute("height"),
    }));
    // axisMax = 0.38; y = round(60 − 48p/0.38); height = round(48p/0.38).
    const expected = fixture.overall.series_probabilities.map((p) => ({
      y: String(round3(60 - (48 * p) / 0.38)),
      height: String(round3((48 * p) / 0.38)),
    }));
    expect(bars).toEqual(expected);
  });

  it("preserves bar-height ratios equal to probability ratios", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={fixture.overall.series_probabilities}
        labels={fixture.scoreline_labels}
      />,
    );
    const heights = Array.from(container.querySelectorAll("rect")).map((r) =>
      Number(r.getAttribute("height")),
    );
    const probs = fixture.overall.series_probabilities;
    for (let i = 0; i < probs.length; i += 1) {
      for (let j = 0; j < probs.length; j += 1) {
        const heightRatio = heights[i] / heights[j];
        const probabilityRatio = probs[i] / probs[j];
        expect(
          Math.abs(heightRatio - probabilityRatio),
        ).toBeLessThan(0.001);
      }
    }
  });

  // Bands drawn as translucent extents on each bar (soft region, not a
  // hard error bar): one rect per bar with fill-opacity < 1.
  it("draws one soft band region per bar from the real band arrays", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={fixture.overall.series_probabilities}
        labels={fixture.scoreline_labels}
        bandLow={fixture.overall.veto_sensitivity.unweighted_band_low}
        bandHigh={fixture.overall.veto_sensitivity.unweighted_band_high}
      />,
    );
    // 4 bars + 4 band regions = 8 rects.
    const rects = Array.from(container.querySelectorAll("rect"));
    expect(rects.length).toBe(8);
    // The band region rects (not the bar rects) carry the translucent
    // neutral-ink fill; every band rect has fill-opacity < 1.
    const bandRects = rects.filter((r) =>
      (r.getAttribute("style") ?? "").includes("--vct-color-text"),
    );
    expect(bandRects.length).toBe(4);
    for (const band of bandRects) {
      const opacity = Number(band.getAttribute("fill-opacity"));
      expect(opacity).toBeGreaterThan(0);
      expect(opacity).toBeLessThan(1);
    }
    // axisMax = 0.5 (bandHigh max). First band spans [0.3, 0.5]: yTop
    // yOf(0.5)=12, yBottom yOf(0.3)=31.2, height 19.2, x span 7..29.
    const firstBand = bandRects[0];
    expect(firstBand.getAttribute("x")).toBe("7");
    expect(firstBand.getAttribute("y")).toBe("12");
    expect(firstBand.getAttribute("height")).toBe("19.2");
  });

  it("places value labels above each bar or band top", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={fixture.overall.series_probabilities}
        labels={fixture.scoreline_labels}
        bandLow={fixture.overall.veto_sensitivity.unweighted_band_low}
        bandHigh={fixture.overall.veto_sensitivity.unweighted_band_high}
      />,
    );
    const yValues = Array.from(
      container.querySelectorAll("[data-scoreline-value]"),
    ).map((t) => t.getAttribute("y"));
    // axisMax = 0.5; label y = min(barTop, bandTop) − 3.
    expect(yValues).toEqual(["9", "18.6", "28.2", "28.2"]);
  });

  // BandExtent <title>s carry the §9 numeric fallback ("spread …").
  it("exposes band spread values via title fallbacks", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={fixture.overall.series_probabilities}
        labels={fixture.scoreline_labels}
        bandLow={fixture.overall.veto_sensitivity.unweighted_band_low}
        bandHigh={fixture.overall.veto_sensitivity.unweighted_band_high}
      />,
    );
    const titles = [...container.querySelectorAll("title")].map(
      (t) => t.textContent,
    );
    expect(titles).toEqual([
      "spread 0.30–0.50",
      "spread 0.20–0.40",
      "spread 0.10–0.30",
      "spread 0.00–0.20",
    ]);
  });
});

describe("ScorelineDistributionBar — band scaling", () => {
  it("makes a band high above the max bar reach full height", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.2, 0.1]}
        labels={["2-0", "2-1"]}
        bandLow={[0.1, 0]}
        bandHigh={[0.6, 0.2]}
      />,
    );
    const rects = Array.from(container.querySelectorAll("rect"));
    const bandRects = rects.filter((r) =>
      (r.getAttribute("style") ?? "").includes("--vct-color-text"),
    );
    // axisMax = 0.6, so band0 top (0.6) maps to y = 12 (full height).
    expect(bandRects[0].getAttribute("y")).toBe("12");
    const bars = rects.filter((r) => r.getAttribute("fill-opacity") === null);
    expect(Number(bars[0].getAttribute("height"))).toBeLessThan(48);
  });
});

describe("ScorelineDistributionBar — Bo5 and ordering", () => {
  // Real Bo5 fixture 9102: six scorelines, six bars, width 216.
  it("renders a six-bar Bo5 distribution from the dev artifact", () => {
    const fixture = fixtureAt(DEV, 1);
    expect(fixture.scoreline_labels.length).toBe(6);
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={fixture.overall.series_probabilities}
        labels={fixture.scoreline_labels}
      />,
    );
    const svg = container.querySelector("svg");
    expect(svg?.getAttribute("viewBox")).toBe("0 0 216 74");
    expect(container.querySelectorAll("rect").length).toBe(6);
    const texts = tickTexts(container).map((t) => t.textContent);
    expect(texts).toEqual(["3-0", "3-1", "3-2", "2-3", "1-3", "0-3"]);
  });

  // Decision D / §6: bars are laid out in outcome_order index order, never
  // re-sorted by probability magnitude.
  it("preserves input index order for a non-monotonic vector (no sorting)", () => {
    const probabilities = [0.05, 0.55, 0.3, 0.1];
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={probabilities}
        labels={["2-0", "2-1", "1-2", "0-2"]}
      />,
    );
    const heights = Array.from(container.querySelectorAll("rect")).map(
      (r) => r.getAttribute("height"),
    );
    // axisMax = 0.55; heights = round(48p / 0.55) in index order.
    expect(heights).toEqual(
      probabilities.map((p) => String(round3((48 * p) / 0.55))),
    );
    const values = Array.from(
      container.querySelectorAll("[data-scoreline-value]"),
    ).map((t) => t.textContent);
    expect(values).toEqual(["5%", "55%", "30%", "10%"]);
  });
});

describe("ScorelineDistributionBar — highlightIndex", () => {
  it("marks exactly one bar when highlightIndex is set", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.5, 0.3, 0.15, 0.05]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
        highlightIndex={2}
      />,
    );
    const marked = container.querySelectorAll("[data-actual-score]");
    expect(marked).toHaveLength(1);
    expect(marked[0].getAttribute("data-actual-score")).toBe("true");
    expect(marked[0].getAttribute("style")).toContain(
      "--vct-color-text",
    );
    const texts = tickTexts(container);
    expect(texts[2].getAttribute("font-weight")).toBe("600");
    expect(texts[0].getAttribute("font-weight")).toBeNull();
    const values = Array.from(
      container.querySelectorAll("[data-scoreline-value]"),
    );
    expect(values[2].getAttribute("font-weight")).toBe("600");
    expect(values[0].getAttribute("font-weight")).toBeNull();
  });

  it("marks nothing when highlightIndex is omitted or null", () => {
    for (const highlightIndex of [undefined, null]) {
      const { container } = render(
        <ScorelineDistributionBar
          probabilities={[0.5, 0.3, 0.15, 0.05]}
          labels={["2-0", "2-1", "1-2", "0-2"]}
          highlightIndex={highlightIndex}
        />,
      );
      expect(container.querySelectorAll("[data-actual-score]")).toHaveLength(
        0,
      );
    }
  });

  it("throws for an out-of-range highlightIndex", () => {
    expect(() =>
      render(
        <ScorelineDistributionBar
          probabilities={[0.5, 0.3, 0.15, 0.05]}
          labels={["2-0", "2-1", "1-2", "0-2"]}
          highlightIndex={4}
        />,
      ),
    ).toThrow(/highlightIndex \(4\) out of range for 4 scorelines/);
    expect(() =>
      render(
        <ScorelineDistributionBar
          probabilities={[0.5, 0.3, 0.15, 0.05]}
          labels={["2-0", "2-1", "1-2", "0-2"]}
          highlightIndex={1.5}
        />,
      ),
    ).toThrow(/highlightIndex \(1.5\) out of range for 4 scorelines/);
  });
});

describe("ScorelineDistributionBar — malformed-input guards", () => {
  // A mismatched overlay or label array would silently drop or misalign
  // data; the component must fail loudly instead.
  it("throws when labels are not parallel to probabilities", () => {
    expect(() =>
      render(
        <ScorelineDistributionBar
          probabilities={[0.5, 0.3, 0.15, 0.05]}
          labels={["2-0", "2-1", "1-2"]}
        />,
      ),
    ).toThrow(/parallel/);
  });

  it("throws when only one band array is supplied", () => {
    expect(() =>
      render(
        <ScorelineDistributionBar
          probabilities={[0.5, 0.3, 0.15, 0.05]}
          labels={["2-0", "2-1", "1-2", "0-2"]}
          bandLow={[0.3, 0.2, 0.1, 0]}
        />,
      ),
    ).toThrow(/together/);
  });
});

describe("ScorelineDistributionBar — text colour guard", () => {
  it("never paints a <text> with a team variable", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.5, 0.3, 0.15, 0.05]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
        bandLow={[0.3, 0.2, 0.1, 0]}
        bandHigh={[0.5, 0.4, 0.3, 0.2]}
      />,
    );
    for (const text of Array.from(container.querySelectorAll("text"))) {
      expect(text.getAttribute("style") ?? "").not.toContain("--vct-team");
    }
  });
});
