// @vitest-environment happy-dom
// page.test.tsx — P41b per-event route tests.

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Artifact } from "@/data/loadArtifact";

import EventPage, {
  generateMetadata,
  generateStaticParams,
  PLACEHOLDER_EVENT_KEY,
} from "./page";

// The page calls notFound() for an unknown key. Mock it to throw a
// sentinel so the rejection is observable.
vi.mock("next/navigation", () => ({
  notFound: () => {
    throw new Error("NOT_FOUND_SENTINEL");
  },
}));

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
  process.env.PRESENTATION_ARTIFACT_PATH =
    "../tests/fixtures/presentation/dev_artifact.json";
});

afterEach(() => {
  cleanup();
  delete process.env.PRESENTATION_DATA_SOURCE;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

describe("generateStaticParams", () => {
  it("returns the dev artifact's event keys in order", async () => {
    const params = await generateStaticParams();
    expect(params).toEqual(
      DEV.events.map((event) => ({ eventKey: event.key })),
    );
  });

  it("returns the placeholder for the off-season artifact", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/edge_off_season.json";
    const params = await generateStaticParams();
    expect(params).toEqual([{ eventKey: PLACEHOLDER_EVENT_KEY }]);
  });
});

describe("generateMetadata", () => {
  it("names the event for a known key", async () => {
    const metadata = await generateMetadata({
      params: Promise.resolve({ eventKey: "9301" }),
    });
    expect(metadata.title).toBe("VCT 2026 EMEA — Stage 3 — VCT Predictor");
  });

  it("returns the not-found title for an unknown key", async () => {
    const metadata = await generateMetadata({
      params: Promise.resolve({ eventKey: "missing" }),
    });
    expect(metadata.title).toBe("Event not found — VCT Predictor");
  });
});

describe("EventPage — notFound path", () => {
  it("calls notFound for an unknown key and for the placeholder", async () => {
    await expect(
      EventPage({ params: Promise.resolve({ eventKey: "999999" }) }),
    ).rejects.toThrow("NOT_FOUND_SENTINEL");
    await expect(
      EventPage({
        params: Promise.resolve({ eventKey: PLACEHOLDER_EVENT_KEY }),
      }),
    ).rejects.toThrow("NOT_FOUND_SENTINEL");
  });
});

describe("EventPage — event sections", () => {
  it("renders Fixtures and Results for 9301 with 3 fixtures and 1 result", async () => {
    const { container } = render(
      await EventPage({ params: Promise.resolve({ eventKey: "9301" }) }),
    );
    expect(container.querySelector("h1")?.textContent).toBe(
      "VCT 2026 EMEA — Stage 3",
    );
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual(["Fixtures", "Results"]);
    const fixturesSection = container.querySelector(
      'section[aria-labelledby="event-fixtures"]',
    );
    const resultsSection = container.querySelector(
      'section[aria-labelledby="event-results"]',
    );
    expect(fixturesSection?.querySelectorAll("ul li")).toHaveLength(3);
    expect(resultsSection?.querySelectorAll("ul li")).toHaveLength(1);
    expect(container.textContent ?? "").toContain("Current");
  });

  it("renders only Results for 9300", async () => {
    const { container } = render(
      await EventPage({ params: Promise.resolve({ eventKey: "9300" }) }),
    );
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual(["Results"]);
  });

  it("renders only Fixtures for the masters event", async () => {
    const { container } = render(
      await EventPage({
        params: Promise.resolve({
          eventKey: "n-valorant-masters-example-2026-b7c60a43",
        }),
      }),
    );
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual(["Fixtures"]);
  });

  it("shows the no-fixtures line for a current event with none", async () => {
    const events = DEV.events.map((event) =>
      event.key === "9301" ? { ...event, n_fixtures: 0 } : event,
    );
    const artifact: Artifact = {
      ...DEV,
      events,
      fixtures: DEV.fixtures.filter(
        (fixture) => fixture.event_key !== "9301",
      ),
    };
    const dir = mkdtempSync(path.join(tmpdir(), "event-page-"));
    const tempPath = path.join(dir, "artifact.json");
    writeFileSync(tempPath, JSON.stringify(artifact));
    try {
      process.env.PRESENTATION_ARTIFACT_PATH = tempPath;
      const { container } = render(
        await EventPage({ params: Promise.resolve({ eventKey: "9301" }) }),
      );
      const headings = Array.from(container.querySelectorAll("h2")).map(
        (h) => h.textContent,
      );
      expect(headings).toEqual(["Fixtures", "Results"]);
      expect(container.textContent ?? "").toContain(
        "No fixtures listed yet.",
      );
      const fixturesSection = container.querySelector(
        'section[aria-labelledby="event-fixtures"]',
      );
      expect(fixturesSection?.querySelector("ul")).toBeNull();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("marks Events for 9301 and Past events for 9300 with aria-current=true", async () => {
    const currentPage = render(
      await EventPage({ params: Promise.resolve({ eventKey: "9301" }) }),
    );
    const current = currentPage.container.querySelectorAll(
      "nav [aria-current]",
    );
    expect(current).toHaveLength(1);
    expect(current[0].textContent).toBe("Events");
    expect(current[0].getAttribute("aria-current")).toBe("true");
    cleanup();
    const pastPage = render(
      await EventPage({ params: Promise.resolve({ eventKey: "9300" }) }),
    );
    const past = pastPage.container.querySelectorAll("nav [aria-current]");
    expect(past).toHaveLength(1);
    expect(past[0].textContent).toBe("Past events");
    expect(past[0].getAttribute("aria-current")).toBe("true");
  });
});
