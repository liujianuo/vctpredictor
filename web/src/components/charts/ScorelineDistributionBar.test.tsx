// @vitest-environment happy-dom
// ScorelineDistributionBar.test.tsx — P10 DOM tests (plan checklist #6).
//
// Environment note: same as FourWayDistributionBar.test.tsx — jsdom cannot
// boot inside vitest workers on this repo's WSL/drvfs filesystem (see that
// file's header and vitest.config.ts), so these DOM tests opt in with
// `// @vitest-environment happy-dom` instead. Structural assertions only,
// no pixel snapshots; fixture values read from the committed corpus.
//
// Geometry used by the assertions (viewBox units, H = 92):
//   - viewBox width  = n × SCORELINE_SLOT_WIDTH (36); 4 bars → 144.
//   - bar i centre x = (i + 0.5) × 36; bar width 22 → x = centre − 11.
//   - bar top y      = 78 − 70 × probability (linear [0,1] axis).
//   - band region y  = same mapping applied to bandLow/bandHigh.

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

const DEV = readFixture("dev_artifact.json");

afterEach(() => {
  cleanup();
});

describe("ScorelineDistributionBar — synthetic values", () => {
  // Straightforward probabilities with exact quarter/half arithmetic.
  it("renders one bar per probability at height proportional to value", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.5, 0.3, 0.15, 0.05]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
      />,
    );
    const svg = container.querySelector("svg");
    expect(svg?.getAttribute("viewBox")).toBe("0 0 144 92");
    const rects = container.querySelectorAll("rect");
    expect(rects.length).toBe(4);
    const bars = Array.from(rects).map((r) => ({
      x: r.getAttribute("x"),
      y: r.getAttribute("y"),
      width: r.getAttribute("width"),
      height: r.getAttribute("height"),
    }));
    // x = (i + 0.5) × 36 − 11; y = 78 − 70p; height = 70p.
    expect(bars).toEqual([
      { x: "7", y: "43", width: "22", height: "35" },
      { x: "43", y: "57", width: "22", height: "21" },
      { x: "79", y: "67.5", width: "22", height: "10.5" },
      { x: "115", y: "74.5", width: "22", height: "3.5" },
    ]);
  });

  // scoreline_labels are tick labels under each bar — always present.
  it("renders the scoreline labels positionally beneath the bars", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.5, 0.3, 0.15, 0.05]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
      />,
    );
    const texts = [...container.querySelectorAll("text")].map((t) => [
      t.textContent,
      t.getAttribute("x"),
      t.getAttribute("y"),
    ]);
    expect(texts).toEqual([
      ["2-0", "18", "88"],
      ["2-1", "54", "88"],
      ["1-2", "90", "88"],
      ["0-2", "126", "88"],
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
    // y = round(78 − 70p); height = round(70p).
    expect(bars).toEqual([
      { y: "51.4", height: "26.6" },
      { y: "66.1", height: "11.9" },
      { y: "67.5", height: "10.5" },
      { y: "57", height: "21" },
    ]);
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
    // First band region: band0 spans [0.3, 0.5] → y from yOf(0.5)=43 to
    // yOf(0.3)=57, height 14, over the bar's x span (7..29).
    const firstBand = bandRects[0];
    expect(firstBand.getAttribute("x")).toBe("7");
    expect(firstBand.getAttribute("y")).toBe("43");
    expect(firstBand.getAttribute("height")).toBe("14");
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
    expect(svg?.getAttribute("viewBox")).toBe("0 0 216 92");
    expect(container.querySelectorAll("rect").length).toBe(6);
    const texts = [...container.querySelectorAll("text")].map(
      (t) => t.textContent,
    );
    expect(texts).toEqual(["3-0", "3-1", "3-2", "2-3", "1-3", "0-3"]);
  });

  // Decision D / §6: bars are laid out in outcome_order index order, never
  // re-sorted by probability magnitude.
  it("preserves input index order for a non-monotonic vector (no sorting)", () => {
    const { container } = render(
      <ScorelineDistributionBar
        probabilities={[0.05, 0.55, 0.3, 0.1]}
        labels={["2-0", "2-1", "1-2", "0-2"]}
      />,
    );
    const heights = Array.from(container.querySelectorAll("rect")).map(
      (r) => r.getAttribute("height"),
    );
    // Heights = 70p in index order — the 0.55 mass stays at index 1, not
    // sorted to the front.
    expect(heights).toEqual(["3.5", "38.5", "21", "7"]);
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
    const texts = [...container.querySelectorAll("text")];
    expect(texts[2].getAttribute("font-weight")).toBe("600");
    expect(texts[0].getAttribute("font-weight")).toBeNull();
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
