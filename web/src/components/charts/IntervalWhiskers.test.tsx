// @vitest-environment happy-dom
// IntervalWhiskers.test.tsx — P10 DOM tests (plan checklist #6).
//
// Environment note: same as FourWayDistributionBar.test.tsx — jsdom cannot
// boot inside vitest workers on this repo's WSL/drvfs filesystem, so these
// DOM tests opt in with `// @vitest-environment happy-dom`. Structural
// assertions only; fixture values read from the committed corpus.
//
// IntervalWhiskers renders the epistemic uncertainty as the classic
// statistical error-bar glyph — a line spanning the interval with
// perpendicular end caps ("I-beam"). Its structure is deliberately distinct
// from BandExtent's soft filled region (plan item 4 / §7.2); this file
// pins the glyph side of that distinction (three <line> elements, no
// filled region, no <pattern>), while BandExtent.test.tsx pins the other
// half.
//
// Null contract: nullable means "not computed", never zero. When
// intervalLow or intervalHigh is null the component renders nothing at all
// — never a zero-width whisker — and that null path has its own test.
//
// Geometry: the whisker spans [low, high] mapped into axis units and
// centred on centreX:
//   x1 = centreX − (high − low)/2 × unitsPerProbability
//   x2 = centreX + (high − low)/2 × unitsPerProbability

import { readFileSync } from "node:fs";
import path from "node:path";

import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render } from "@testing-library/react";

import { IntervalWhiskers } from "./IntervalWhiskers";

/** A played map record, narrowed to the fields these tests read. */
interface JsonPerMap {
  map_name: string;
  interval_low: number[] | null;
  interval_high: number[] | null;
}

/** The artifact root, narrowed to the fields these tests read. */
interface JsonArtifact {
  fixtures: Array<{
    overall: { per_map: JsonPerMap[] };
  }>;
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
const EDGE_INTERVALS_ABSENT = readFixture("edge_intervals_absent.json");

afterEach(() => {
  cleanup();
});

describe("IntervalWhiskers — synthetic values", () => {
  // Straightforward symmetric interval: half-span (0.5−0.3)/2 × 320 = 32
  // around centreX 100 → line from 68 to 132.
  it("renders a main line plus two perpendicular end caps", () => {
    const { container } = render(
    <svg>
    <IntervalWhiskers
            centreX={100}
            intervalLow={0.3}
            intervalHigh={0.5}
            unitsPerProbability={320}
            y={22}
          />,
    </svg>
  );
    const lines = container.querySelectorAll("line");
    expect(lines.length).toBe(3);
    // Main line: horizontal (y1 === y2 === y).
    const main = [...lines].find(
      (l) =>
        l.getAttribute("y1") === l.getAttribute("y2") &&
        l.getAttribute("y1") === "22",
    );
    expect(main?.getAttribute("x1")).toBe("68");
    expect(main?.getAttribute("x2")).toBe("132");
    // Caps: vertical lines at exactly the main line's endpoints, spanning
    // y ± (WHISKER_CAP_LENGTH / 2) = 22 ± 2.
    const caps = [...lines].filter(
      (l) => l.getAttribute("x1") === l.getAttribute("x2"),
    );
    expect(caps.length).toBe(2);
    const capXs = caps.map((c) => c.getAttribute("x1")).sort();
    expect(capXs).toEqual(["132", "68"]);
    for (const cap of caps) {
      expect(cap.getAttribute("y1")).toBe("20");
      expect(cap.getAttribute("y2")).toBe("24");
    }
  });

  // The <title> is the §9 numeric fallback ("interval 0.30–0.50").
  it("exposes the interval values via an interval title fallback", () => {
    const { container } = render(
    <svg>
    <IntervalWhiskers
            centreX={100}
            intervalLow={0.3}
            intervalHigh={0.5}
            unitsPerProbability={320}
            y={22}
          />,
    </svg>
  );
    expect(container.querySelector("title")?.textContent).toBe(
      "interval 0.30–0.50",
    );
  });

  // Structural distinctness from BandExtent (glyph side): hard lines with
  // caps, and NO filled region, no pattern, no translucent fill.
  it("emits no filled region — a line glyph, not a shaded region", () => {
    const { container } = render(
    <svg>
    <IntervalWhiskers
            centreX={100}
            intervalLow={0.3}
            intervalHigh={0.5}
            unitsPerProbability={320}
            y={22}
          />,
    </svg>
  );
    expect(container.querySelectorAll("rect").length).toBe(0);
    expect(container.querySelectorAll("pattern").length).toBe(0);
    const anyLine = container.querySelector("line");
    expect((anyLine?.getAttribute("style") ?? "")).toContain(
      "var(--vct-color-text)",
    );
  });
});

describe("IntervalWhiskers — real dev_artifact values (Lotus, fixture 9101)", () => {
  // Real per-map intervals from the committed corpus, fed with the exact
  // axis mapping FourWayDistributionBar uses: slice-0 centre x = 80 on a
  // 320-unit axis, interval [0.375, 0.625] → span [40, 120].
  it("renders the real Lotus interval as a centred whisker", () => {
    const lotus = DEV.fixtures[0].overall.per_map[0];
    expect(lotus.map_name).toBe("Lotus");
    const low = lotus.interval_low![0];
    const high = lotus.interval_high![0];
    expect([low, high]).toEqual([0.375, 0.625]);
    const { container } = render(
    <svg>
    <IntervalWhiskers
            centreX={80}
            intervalLow={low}
            intervalHigh={high}
            unitsPerProbability={320}
            y={22}
          />,
    </svg>
  );
    const main = [...container.querySelectorAll("line")].find(
      (l) => l.getAttribute("y1") === l.getAttribute("y2"),
    );
    expect(main?.getAttribute("x1")).toBe("40");
    expect(main?.getAttribute("x2")).toBe("120");
    // fmt2 fallback: 0.375 → "0.38", 0.625 → "0.63".
    expect(container.querySelector("title")?.textContent).toBe(
      "interval 0.38–0.63",
    );
  });
});

describe("IntervalWhiskers — null contract", () => {
  // Nullable means "not computed", never zero: a null endpoint must render
  // nothing at all — never a zero-width whisker (dedicated null path per
  // plan #6; edge_intervals_absent has per-map intervals null).
  it("renders nothing when intervalLow is null", () => {
    const map = EDGE_INTERVALS_ABSENT.fixtures[0].overall.per_map[0];
    expect(map.interval_low).toBeNull();
    const { container } = render(
    <svg>
    <IntervalWhiskers
            centreX={80}
            intervalLow={null}
            intervalHigh={0.625}
            unitsPerProbability={320}
            y={22}
          />,
    </svg>
  );
    expect(container.querySelectorAll("line").length).toBe(0);
    expect(container.querySelectorAll("title").length).toBe(0);
    // The host <svg> wrapper renders but contains no glyph content.
    const host = container.querySelector("svg");
    expect(host?.querySelectorAll("line, rect, g, title").length).toBe(0);
  });

  it("renders nothing when intervalHigh is null", () => {
    const { container } = render(
    <svg>
    <IntervalWhiskers
            centreX={80}
            intervalLow={0.375}
            intervalHigh={null}
            unitsPerProbability={320}
            y={22}
          />,
    </svg>
  );
    expect(container.querySelectorAll("line").length).toBe(0);
    expect(container.querySelectorAll("title").length).toBe(0);
  });

  // Defensive: an inverted interval (low > high) still renders a sane,
  // non-negative span rather than a backwards line.
  it("normalises an inverted interval to a positive span", () => {
    const { container } = render(
    <svg>
    <IntervalWhiskers
            centreX={100}
            intervalLow={0.5}
            intervalHigh={0.3}
            unitsPerProbability={320}
            y={22}
          />,
    </svg>
  );
    const main = [...container.querySelectorAll("line")].find(
      (l) => l.getAttribute("y1") === l.getAttribute("y2"),
    );
    expect(main?.getAttribute("x1")).toBe("68");
    expect(main?.getAttribute("x2")).toBe("132");
    expect(container.querySelector("title")?.textContent).toBe(
      "interval 0.30–0.50",
    );
  });
});
