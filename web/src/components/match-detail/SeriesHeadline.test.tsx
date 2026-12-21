// @vitest-environment happy-dom
// SeriesHeadline.test.tsx — P12 DOM + pure-function tests for the series
// headline (plan item 2).
//
// Environment note: DOM tests use `// @vitest-environment happy-dom` per
// vitest.config.ts (jsdom exceeds vitest's worker-start budget on this
// WSL/drvfs filesystem). Assertions are structural/textual, never pixel
// snapshots. Fixture JSON is read from the committed P7b corpus via a
// relative path from web/ — never hand-copied.
//
// Data note (plan assumption 5): every committed fixture is team_a-favoured
// (dev_artifact 9101 is 0.55), so the team_b branch and the exactly-0.5 tie
// branch are covered with synthetic values rather than a new fixture file
// (fixture authorship is P7b's, not P12's).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact } from "@/data/loadArtifact";

import { SeriesHeadline, favouriteSide, formatPercent } from "./SeriesHeadline";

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

const DEV = readArtifact("dev_artifact.json");
const DEV_FIXTURE = DEV.fixtures[0];

describe("favouriteSide / formatPercent — pure helpers", () => {
  it("classifies above, below, and exactly at 0.5", () => {
    expect(favouriteSide(0.55)).toBe("a");
    expect(favouriteSide(0.45)).toBe("b");
    // Exactly 0.5 is a tie, not a silent team_a fallthrough.
    expect(favouriteSide(0.5)).toBe("even");
    // Non-finite values are outside the schema but must not pick a team.
    expect(favouriteSide(Number.NaN)).toBe("even");
  });

  it("rounds probabilities to whole percent", () => {
    expect(formatPercent(0.55)).toBe("55%");
    expect(formatPercent(0.5)).toBe("50%");
    // 0.125 -> 12.5 -> rounded away from zero, matching the chart labels.
    expect(formatPercent(0.125)).toBe("13%");
  });
});

describe("SeriesHeadline — rendering", () => {
  // Real corpus value: dev_artifact 9101, Team Alpha vs Team Bravo at 0.55.
  it("names team A and its win percentage for the real dev fixture", () => {
    expect(DEV_FIXTURE.overall.p_a_wins_series).toBe(0.55);
    const { container } = render(
      <SeriesHeadline
        teamAName={DEV_FIXTURE.team_a.name}
        teamBName={DEV_FIXTURE.team_b.name}
        pAWinsSeries={DEV_FIXTURE.overall.p_a_wins_series}
      />,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Team Alpha");
    expect(text).toContain("55% to win the series");
    expect(text).not.toContain("Team Bravo");
    // Team A position carries a side wrapper + A swatch (not "favourite").
    const side = container.querySelector('[data-side="a"]');
    expect(side?.textContent).toBe("Team Alpha");
    expect(
      side?.querySelector('[data-side-swatch="a"]')?.getAttribute("aria-hidden"),
    ).toBe("true");
  });

  // Data gap (assumption 5): synthetic team_b-favoured case — the percentage
  // must be the complement of p_a, never p_a itself.
  it("names team B and the complementary percentage when p_a < 0.5", () => {
    const { container } = render(
      <SeriesHeadline
        teamAName="Team Alpha"
        teamBName="Team Bravo"
        pAWinsSeries={0.45}
      />,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Team Bravo");
    expect(text).toContain("55% to win the series");
    expect(text).not.toContain("Team Alpha");
    expect(container.querySelector('[data-side="b"]')?.textContent).toBe(
      "Team Bravo",
    );
    expect(
      container.querySelector('[data-side-swatch="b"]'),
    ).not.toBeNull();
  });

  // Exactly 0.5 is a genuine coin flip: neutral copy, no team named and no
  // A/B side class (claiming a favourite would overstate the model).
  it("renders a neutral even-matchup headline at exactly 0.5", () => {
    const { container } = render(
      <SeriesHeadline
        teamAName="Team Alpha"
        teamBName="Team Bravo"
        pAWinsSeries={0.5}
      />,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Even matchup");
    expect(text).toContain("50% to win the series");
    expect(text).not.toContain("Team Alpha");
    expect(text).not.toContain("Team Bravo");
    expect(container.querySelector("[data-side]")).toBeNull();
    expect(container.querySelector("[data-side-swatch]")).toBeNull();
  });
});
