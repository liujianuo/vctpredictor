// @vitest-environment happy-dom
// page.test.tsx — P41b/P45 Events index tests.

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { Artifact, EventSummary } from "@/data/loadArtifact";
import { eventHref } from "@/routes";

import EventsPage from "./page";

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

/**
 * Strips one trailing slash from an href for comparison, preserving "/".
 *
 * @param href - The rendered href attribute, or null/undefined.
 * @returns The href with one trailing slash removed, or the input unchanged.
 * @throws Nothing.
 */
function normalizeHref(
  href: string | null | undefined,
): string | null | undefined {
  if (href === null || href === undefined || href === "/") {
    return href;
  }
  return href.replace(/\/$/, "");
}

const DEV = readArtifact("dev_artifact.json");
const INTRO = "Open an event to see the forecast for each of its matches.";

beforeEach(() => {
  process.env.PRESENTATION_DATA_SOURCE = "bundled";
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

afterEach(() => {
  cleanup();
  delete process.env.PRESENTATION_DATA_SOURCE;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

describe("Events page — dev artifact", () => {
  it("renders Current then Upcoming with event links and row meta", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const { container } = render(await EventsPage());
    expect(container.querySelector("h1")?.textContent).toBe("Events");
    expect(container.textContent ?? "").toContain(INTRO);
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual(["Current", "Upcoming"]);
    const h3Links = Array.from(container.querySelectorAll("h3 a"));
    expect(h3Links.map((a) => a.textContent)).toEqual([
      "VCT 2026 EMEA — Stage 3",
      "Valorant Masters Example 2026",
    ]);
    expect(
      h3Links.map((a) => normalizeHref(a.getAttribute("href"))),
    ).toEqual([
      normalizeHref(eventHref("9301")),
      normalizeHref(eventHref("n-valorant-masters-example-2026-b7c60a43")),
    ]);
    const rows = Array.from(container.querySelectorAll("main li"));
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent ?? "").toContain("3 fixtures");
    expect(rows[0].textContent ?? "").toContain("1 result");
    expect(rows[1].textContent ?? "").toContain("1 fixture");
    expect(container.querySelectorAll("h3").length).toBe(2);
    expect(container.textContent ?? "").not.toContain(
      "VCT 2026 EMEA — Stage 2",
    );
    const hrefs = Array.from(container.querySelectorAll("a")).map((a) =>
      normalizeHref(a.getAttribute("href")),
    );
    expect(hrefs).not.toContain(normalizeHref(eventHref("9300")));
    expect(
      hrefs.filter((href) => (href ?? "").startsWith("/match/")),
    ).toEqual([]);
  });
});

describe("Events page — off-season artifact", () => {
  it("shows the empty paragraph, a Past events link, no intro line", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/edge_off_season.json";
    const { container } = render(await EventsPage());
    expect(container.textContent ?? "").toContain(
      "No current or upcoming events.",
    );
    expect(container.textContent ?? "").not.toContain(INTRO);
    const main = container.querySelector("main");
    const hrefs = Array.from(main?.querySelectorAll("a") ?? []).map((a) =>
      normalizeHref(a.getAttribute("href")),
    );
    expect(hrefs).toContain(normalizeHref("/past/"));
  });
});

describe("Events page — only upcoming events", () => {
  it("omits the Current heading", async () => {
    const events: EventSummary[] = DEV.events.filter(
      (event) => event.key !== "9301",
    );
    const artifact: Artifact = {
      ...DEV,
      events,
      fixtures: DEV.fixtures.filter((fixture) => fixture.event_key !== "9301"),
      results: DEV.results.filter((result) => result.event_key !== "9301"),
    };
    const dir = mkdtempSync(path.join(tmpdir(), "events-page-"));
    const tempPath = path.join(dir, "artifact.json");
    writeFileSync(tempPath, JSON.stringify(artifact));
    try {
      process.env.PRESENTATION_ARTIFACT_PATH = tempPath;
      const { container } = render(await EventsPage());
      const headings = Array.from(container.querySelectorAll("h2")).map(
        (h) => h.textContent,
      );
      expect(headings).toEqual(["Upcoming"]);
      expect(container.textContent ?? "").toContain(INTRO);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
