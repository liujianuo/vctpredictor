// @vitest-environment happy-dom
// a11y.test.tsx — P25 automated accessibility audit (plan item 10).
//
// Runs axe-core over every screen with the color-contrast rule disabled
// (happy-dom has no layout, so contrast is covered by contrast.test.ts
// instead). The expected result is zero violations; any violation found
// here is a real accessibility bug to fix in the component.

import { readFileSync } from "node:fs";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import axe from "axe-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import Home from "./page";
import MatchPage from "./match/[matchId]/page";
import MethodologyPage from "./methodology/page";
import NotFound from "./not-found";

/**
 * Reads one committed presentation fixture from the repo-root corpus.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact object.
 * @throws Propagates the fs error / JSON.parse error on missing/malformed
 *   content.
 */
function readArtifact(fileName: string): {
  generated_at: string;
  fixtures: Array<{ match_id: string }>;
  results: Array<{ match_id: string }>;
} {
  const fixturePath = path.join(
    process.cwd(),
    "..",
    "tests",
    "fixtures",
    "presentation",
    fileName,
  );
  return JSON.parse(readFileSync(fixturePath, "utf8"));
}

/**
 * Points `getArtifact()` at one corpus fixture via the env override.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns Nothing.
 * @throws Nothing.
 */
function setArtifact(fileName: string): void {
  process.env.PRESENTATION_ARTIFACT_PATH =
    `../tests/fixtures/presentation/${fileName}`;
}

/**
 * Runs axe over a rendered container and asserts zero violations.
 *
 * @param container - The rendered root element to audit.
 * @returns A promise resolving after the assertion.
 * @throws Propagates the axe promise rejection on a runtime failure.
 */
async function expectNoViolations(container: HTMLElement): Promise<void> {
  const results = await axe.run(container, {
    rules: { "color-contrast": { enabled: false } },
  });
  expect(results.violations).toEqual([]);
}

beforeEach(() => {
  process.env.PRESENTATION_DATA_SOURCE = "bundled";
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

afterEach(() => {
  cleanup();
  delete process.env.PRESENTATION_DATA_SOURCE;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

describe("axe-core audit", () => {
  it("Home (dev_artifact.json) has no violations", async () => {
    setArtifact("dev_artifact.json");
    const { container } = render(await Home());
    await expectNoViolations(container);
  });

  it("Home (edge_off_season.json) has no violations", async () => {
    setArtifact("edge_off_season.json");
    const { container } = render(await Home());
    await expectNoViolations(container);
  });

  it("every match page (dev_artifact.json) has no violations", async () => {
    setArtifact("dev_artifact.json");
    const artifact = readArtifact("dev_artifact.json");
    for (const fixture of artifact.fixtures) {
      cleanup();
      const { container } = render(
        await MatchPage({
          params: Promise.resolve({ matchId: fixture.match_id }),
        }),
      );
      await expectNoViolations(container);
    }
  });

  it("every result page (dev_artifact.json) has no violations", async () => {
    setArtifact("dev_artifact.json");
    const artifact = readArtifact("dev_artifact.json");
    for (const result of artifact.results) {
      cleanup();
      const { container } = render(
        await MatchPage({
          params: Promise.resolve({ matchId: result.match_id }),
        }),
      );
      await expectNoViolations(container);
    }
  });

  it("NotFound has no violations", async () => {
    const { container } = render(<NotFound />);
    await expectNoViolations(container);
  });

  it("Methodology (dev_artifact.json) has no violations", async () => {
    setArtifact("dev_artifact.json");
    const { container } = render(await MethodologyPage());
    await expectNoViolations(container);
  });

  it("Methodology (edge_off_season.json) has no violations", async () => {
    setArtifact("edge_off_season.json");
    const { container } = render(await MethodologyPage());
    await expectNoViolations(container);
  });
});
