// @vitest-environment happy-dom
// OverallResultPanel.test.tsx — P12 integration test for the Tier-A
// container (plan item 6), importing through the barrel exactly as a future
// match-detail page will.
//
// Environment note: happy-dom per vitest.config.ts. Assertions are
// structural/textual. This is deliberately a smoke-level integration test:
// items 2-5 carry the detailed per-section assertions in their own files, so
// this file pins only that one render carries all four sections' signature
// content (mirroring `FixtureList.test.tsx`'s integration-style test).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact } from "@/data/loadArtifact";

import { OverallResultPanel } from "./index";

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

/** All <title> texts inside a rendered container, for structural assertions. */
function titles(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll("title")).map(
    (title) => title.textContent ?? "",
  );
}

const DEV = readArtifact("dev_artifact.json");
const DEV_FIXTURE = DEV.fixtures[0];

describe("OverallResultPanel — dev_artifact fixture 9101", () => {
  it("renders all four Tier-A sections in one panel", () => {
    const { container } = render(
      <OverallResultPanel
        fixture={DEV_FIXTURE}
        intervalsPresent={DEV.intervals_present}
      />,
    );
    const text = container.textContent ?? "";

    // Headline: team A favoured at 55%.
    expect(text).toContain("Team Alpha");
    expect(text).toContain("55% to win the series");

    // Scoreline distribution: labelled bars + the band overlay's titles.
    expect(text).toContain("Series scoreline distribution");
    expect(text).toContain("2-0");
    expect(text).toContain("Mean veto band width: 0.20");
    expect(text).toContain("Veto impact: high");
    expect(text).toContain("Marginal, not joint");
    expect(titles(container)).toContain("spread 0.30–0.50");

    // Per-map epistemic section: names + always-visible backing counts.
    expect(text).toContain("Epistemic uncertainty by map");
    expect(text).toContain("Lotus");
    expect(text).toContain("14 prior maps");
    expect(text).toContain("Sunset");
    expect(text).toContain("5 prior maps");

    // The flip note stays silent for this fixture (top veto does not flip),
    // so the panel is not manufacturing a headline claim.
    expect(text).not.toContain("flips the favourite");

    // 1 scoreline svg + 3 per-map four-way svgs, none wrapped in a way that
    // hides its <title> from the accessibility tree.
    expect(container.querySelectorAll("svg").length).toBe(4);
    expect(
      titles(container).filter((title) => title.startsWith("interval "))
        .length,
    ).toBe(8);
    expect(text).not.toContain("Interval estimates are not available");
  });
});

describe("OverallResultPanel — intervals absent export", () => {
  it("passes intervalsPresent through and shows the absence note", () => {
    const artifact = readArtifact("edge_intervals_absent.json");
    const { container } = render(
      <OverallResultPanel
        fixture={artifact.fixtures[0]}
        intervalsPresent={artifact.intervals_present}
      />,
    );
    const text = container.textContent ?? "";
    expect(artifact.intervals_present).toBe(false);
    expect(text).toContain("Interval estimates are not available");
    expect(
      titles(container).filter((title) => title.startsWith("interval ")),
    ).toEqual([]);
    // Backing counts are still the fallback evidence.
    expect(text).toContain("11 prior maps");
  });
});
