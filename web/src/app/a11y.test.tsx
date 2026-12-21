// @vitest-environment happy-dom
// a11y.test.tsx — P25 automated accessibility audit (plan item 10).
//
// Runs axe-core over every screen with the color-contrast rule disabled
// (happy-dom has no layout, so contrast is covered by contrast.test.ts
// instead). The expected result is zero violations; any violation found
// here is a real accessibility bug to fix in the component.

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import axe from "axe-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { FixtureRow } from "@/components/fixtures/FixtureRow";
import type { Artifact } from "@/data/loadArtifact";

import EventPage from "./events/[eventKey]/page";
import EventsPage from "./events/page";
import Home from "./page";
import MatchPage from "./match/[matchId]/page";
import MethodologyPage from "./methodology/page";
import NotFound from "./not-found";
import PastPage from "./past/page";

/**
 * Reads one committed presentation fixture from the repo-root corpus.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact object.
 * @throws Propagates the fs error / JSON.parse error on missing/malformed
 *   content.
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

  it("every edge-corpus home and match page (null colours) has no violations", async () => {
    const edgeFiles = [
      "edge_intervals_absent.json",
      "edge_low_coverage.json",
      "edge_stale_generated_at.json",
      "edge_unanimous_favourite.json",
      "edge_zero_backing.json",
    ];
    for (const file of edgeFiles) {
      setArtifact(file);
      cleanup();
      const home = render(await Home());
      await expectNoViolations(home.container);
      const artifact = readArtifact(file);
      for (const fixture of artifact.fixtures) {
        cleanup();
        const page = render(
          await MatchPage({
            params: Promise.resolve({ matchId: fixture.match_id }),
          }),
        );
        await expectNoViolations(page.container);
      }
    }
  });

  it("FixtureRow with a real logo img inside the link has no violations", async () => {
    const devPath = path.join(
      process.cwd(),
      "..",
      "tests",
      "fixtures",
      "presentation",
      "dev_artifact.json",
    );
    const dev = JSON.parse(readFileSync(devPath, "utf8")) as Artifact;
    const fixture = structuredClone(dev.fixtures[0]);
    fixture.team_a.logo = "/logos/101.png";
    const original = Object.getOwnPropertyDescriptor(
      HTMLImageElement.prototype,
      "naturalWidth",
    );
    Object.defineProperty(HTMLImageElement.prototype, "naturalWidth", {
      configurable: true,
      get: () => 64,
    });
    try {
      const { container } = render(
        <ul>
          <FixtureRow fixture={fixture} />
        </ul>,
      );
      expect(container.querySelector('img[alt=""]')).not.toBeNull();
      await expectNoViolations(container);
    } finally {
      if (original === undefined) {
        delete (HTMLImageElement.prototype as { naturalWidth?: number })
          .naturalWidth;
      } else {
        Object.defineProperty(
          HTMLImageElement.prototype,
          "naturalWidth",
          original,
        );
      }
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

  it("Methodology (temporary model-form metrics artifact) has no violations", async () => {
    const artifact: Artifact = {
      ...DEV,
      model_version: "abc1234",
      metrics: {
        ...DEV.metrics,
        model_version: "deadbeef",
        map_model_form: "m48_sep_wide",
      },
    };
    const dir = mkdtempSync(path.join(tmpdir(), "a11y-world-"));
    const tempPath = path.join(dir, "artifact.json");
    writeFileSync(tempPath, JSON.stringify(artifact));
    try {
      process.env.PRESENTATION_ARTIFACT_PATH = tempPath;
      const { container } = render(await MethodologyPage());
      await expectNoViolations(container);
    } finally {
      cleanup();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("Home (temporary window artifact) has no violations", async () => {
    const artifact: Artifact = {
      ...DEV,
      home: {
        ...DEV.home,
        mode: "window",
        window_days: 7,
        match_ids: ["9102", "9101"],
      },
      fixtures: DEV.fixtures.map((fixture) => ({
        ...fixture,
        in_home_window:
          fixture.match_id === "9102" || fixture.match_id === "9101",
      })),
    };
    const dir = mkdtempSync(path.join(tmpdir(), "a11y-window-"));
    const tempPath = path.join(dir, "artifact.json");
    writeFileSync(tempPath, JSON.stringify(artifact));
    try {
      process.env.PRESENTATION_ARTIFACT_PATH = tempPath;
      const { container } = render(await Home());
      await expectNoViolations(container);
    } finally {
      cleanup();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("Events (dev_artifact.json) has no violations", async () => {
    setArtifact("dev_artifact.json");
    const { container } = render(await EventsPage());
    await expectNoViolations(container);
  });

  it("Events (edge_off_season.json) has no violations", async () => {
    setArtifact("edge_off_season.json");
    const { container } = render(await EventsPage());
    await expectNoViolations(container);
  });

  it("Past events (dev_artifact.json) has no violations", async () => {
    setArtifact("dev_artifact.json");
    const { container } = render(await PastPage());
    await expectNoViolations(container);
  });

  it("Past events (edge_off_season.json) has no violations", async () => {
    setArtifact("edge_off_season.json");
    const { container } = render(await PastPage());
    await expectNoViolations(container);
  });

  it("every event page (dev_artifact.json) has no violations", async () => {
    setArtifact("dev_artifact.json");
    const artifact = readArtifact("dev_artifact.json");
    for (const event of artifact.events) {
      cleanup();
      const { container } = render(
        await EventPage({
          params: Promise.resolve({ eventKey: event.key }),
        }),
      );
      await expectNoViolations(container);
    }
  });
});
