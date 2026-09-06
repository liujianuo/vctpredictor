// @vitest-environment happy-dom
// BandExtent.test.tsx — P10 DOM tests (plan checklist #6).
//
// Environment note: same as FourWayDistributionBar.test.tsx — jsdom cannot
// boot inside vitest workers on this repo's WSL/drvfs filesystem, so these
// DOM tests opt in with `// @vitest-environment happy-dom`. Structural
// assertions only; fixture values read from the committed corpus.
//
// BandExtent renders the veto-driven structural spread as a translucent
// shaded REGION (soft, not a hard error bar — it must not read as more
// precise than it is). Its structure is deliberately distinct from
// IntervalWhiskers' line-with-caps I-beam (plan item 4 / §7.2: the two
// uncertainty treatments stay visually distinct); this file pins the
// region side of that distinction (a filled rect, fill-opacity < 1, and no
// <line> elements at all), while IntervalWhiskers.test.tsx pins the other
// half.

import { readFileSync } from "node:fs";
import path from "node:path";

import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render } from "@testing-library/react";

import { BandExtent } from "./BandExtent";

/** The overall result record, narrowed to the fields these tests read. */
interface JsonOverall {
  veto_sensitivity: {
    unweighted_band_low: number[];
    unweighted_band_high: number[];
  };
}

/** The artifact root, narrowed to the fields these tests read. */
interface JsonArtifact {
  fixtures: Array<{ overall: JsonOverall }>;
}

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from).
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact, typed to the narrow subset of fields these
 *   tests read.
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

const DEV = readFixture("dev_artifact.json");

afterEach(() => {
  cleanup();
});

describe("BandExtent — synthetic values", () => {
  // A bare probability + band pair, standalone (decoupled from any parent
  // bar's coordinate system): the consumer maps probabilities to axis
  // positions and passes the resulting region box.
  it("renders a translucent region rect spanning the given box", () => {
    const { container } = render(
    <svg>
    <BandExtent
            x={5}
            width={20}
            yTop={30}
            yBottom={60}
            bandLow={0.1}
            bandHigh={0.5}
          />,
    </svg>
  );
    const rects = container.querySelectorAll("rect");
    expect(rects.length).toBe(1);
    const rect = rects[0];
    expect(rect.getAttribute("x")).toBe("5");
    expect(rect.getAttribute("y")).toBe("30");
    expect(rect.getAttribute("width")).toBe("20");
    expect(rect.getAttribute("height")).toBe("30");
    // Soft region: translucent neutral-ink fill, fill-opacity < 1.
    expect((rect.getAttribute("style") ?? "")).toContain(
      "var(--vct-color-text)",
    );
    const opacity = Number(rect.getAttribute("fill-opacity"));
    expect(opacity).toBeGreaterThan(0);
    expect(opacity).toBeLessThan(1);
  });

  // The <title> is the §9 numeric fallback ("spread 0.10–0.50").
  it("exposes the band values via a spread title fallback", () => {
    const { container } = render(
    <svg>
    <BandExtent
            x={0}
            width={22}
            yTop={43}
            yBottom={57}
            bandLow={0.1}
            bandHigh={0.5}
          />,
    </svg>
  );
    expect(container.querySelector("title")?.textContent).toBe(
      "spread 0.10–0.50",
    );
  });

  // Structural distinctness from IntervalWhiskers (region side): a filled
  // region with NO line glyphs and no cap lines.
  it("emits no line elements — a region, not an error-bar glyph", () => {
    const { container } = render(
    <svg>
    <BandExtent
            x={0}
            width={22}
            yTop={43}
            yBottom={57}
            bandLow={0.3}
            bandHigh={0.5}
          />,
    </svg>
  );
    expect(container.querySelectorAll("line").length).toBe(0);
    expect(container.querySelectorAll("pattern").length).toBe(0);
  });
});

describe("BandExtent — real dev_artifact values (fixture 9101)", () => {
  // Bo3 fixture 9101 scoreline 0: band [0.3, 0.5] on the linear [0,1] axis
  // (y = 78 − 70p) over the first bar's x span (7..29) — the exact box
  // ScorelineDistributionBar computes for that entry.
  it("renders the real band0 region geometry from the dev artifact", () => {
    const fixture = DEV.fixtures[0];
    const low = fixture.overall.veto_sensitivity.unweighted_band_low[0];
    const high = fixture.overall.veto_sensitivity.unweighted_band_high[0];
    expect([low, high]).toEqual([0.3, 0.5]);
    const yOf = (p: number): number => 78 - 70 * p;
    const { container } = render(
    <svg>
    <BandExtent
            x={7}
            width={22}
            yTop={yOf(high)}
            yBottom={yOf(low)}
            bandLow={low}
            bandHigh={high}
          />,
    </svg>
  );
    const rect = container.querySelector("rect");
    expect(rect?.getAttribute("y")).toBe("43"); // yOf(0.5)
    expect(rect?.getAttribute("height")).toBe("14"); // yOf(0.3) − yOf(0.5)
    expect(container.querySelector("title")?.textContent).toBe(
      "spread 0.30–0.50",
    );
  });
});

describe("BandExtent — defensive edge cases", () => {
  // An inverted (low > high) band pair must not paint upside down or emit
  // a lying title: the region renders from the sorted endpoints.
  it("handles an inverted band pair without painting upside down", () => {
    const { container } = render(
    <svg>
    <BandExtent
            x={0}
            width={22}
            yTop={57}
            yBottom={43}
            bandLow={0.5}
            bandHigh={0.3}
          />,
    </svg>
  );
    const rect = container.querySelector("rect");
    // Parent passed yTop > yBottom (region inverted): rendered height is
    // zero rather than a negative-height rect.
    expect(Number(rect?.getAttribute("height"))).toBe(0);
    // Title still reports the band sorted, low–high.
    expect(container.querySelector("title")?.textContent).toBe(
      "spread 0.30–0.50",
    );
  });
});
