// @vitest-environment happy-dom
// home.test.tsx — P34 home page tests: h1, the Upcoming fixtures and
// Results sections, the methodology link, and the empty states.

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { Artifact } from "@/data/loadArtifact";

import Home from "./page";

/**
 * Reads one committed presentation fixture from the repo-root corpus.
 *
 * @param fileName - Basename of the fixture JSON.
 * @returns The parsed artifact cast to `Artifact`.
 * @throws Propagates the fs error / JSON.parse error on missing or
 *   malformed content.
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

beforeEach(() => {
  process.env.PRESENTATION_DATA_SOURCE = "bundled";
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

afterEach(() => {
  cleanup();
  delete process.env.PRESENTATION_DATA_SOURCE;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

describe("Home — dev artifact", () => {
  it("renders the h1, both section h2s and two result rows", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const { container } = render(await Home());
    expect(container.querySelector("h1")?.textContent).toBe("VCT Predictor");
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual(["Upcoming fixtures", "Results"]);
    const resultsSection = container.querySelector(
      'section[aria-labelledby="home-results"]',
    );
    expect(resultsSection?.querySelectorAll("li")).toHaveLength(
      DEV.results.length,
    );
    const text = container.textContent ?? "";
    expect(text).not.toContain("Retrospective");
    expect(text).not.toContain("retrospective");
    expect(text).not.toContain("Live forecast");
    expect(text).not.toContain("re-forecast");
    expect(text).not.toContain("updated model");
  });
});

describe("Home — off-season artifact", () => {
  it("renders both empty states", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/edge_off_season.json";
    const { container } = render(await Home());
    const text = container.textContent ?? "";
    expect(text).toContain("No upcoming fixtures");
    expect(text).toContain("No finished matches yet.");
  });
});

describe("Home — temporary artifact with no fixtures", () => {
  it("still lists both results and shows the upcoming empty state", async () => {
    const dir = mkdtempSync(path.join(tmpdir(), "home-page-"));
    const tempPath = path.join(dir, "dev_artifact.json");
    const altered = { ...DEV, fixtures: [] };
    writeFileSync(tempPath, JSON.stringify(altered));
    try {
      process.env.PRESENTATION_ARTIFACT_PATH = tempPath;
      const { container } = render(await Home());
      const text = container.textContent ?? "";
      expect(text).toContain("No upcoming fixtures");
      const resultsSection = container.querySelector(
        'section[aria-labelledby="home-results"]',
      );
      expect(resultsSection?.querySelectorAll("li")).toHaveLength(
        DEV.results.length,
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
