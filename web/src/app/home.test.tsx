// @vitest-environment happy-dom
// home.test.tsx — P41b Home page tests: mode-driven heading, sub-lines,
// fixture ordering, empty state and removal of the Results section.

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { Artifact } from "@/data/loadArtifact";
import { matchHref } from "@/routes";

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

/**
 * Lists the match ids linked from fixture rows inside `<main>`, in DOM
 * order.
 *
 * @param container - The rendered page container.
 * @returns The match id from each row's link href, in DOM order.
 * @throws Error — when a link href does not match the `/match/<id>` shape.
 */
function rowMatchIds(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll("main li a")).map((link) => {
    const href = normalizeHref(link.getAttribute("href"));
    const match = /^\/match\/([^/]+)$/.exec(href ?? "");
    if (match === null) {
      throw new Error(`unexpected row link href: ${String(href)}`);
    }
    return decodeURIComponent(match[1]);
  });
}

/**
 * Writes a temporary artifact JSON under a fresh temp directory and returns
 * its path plus a cleanup callback.
 *
 * @param artifact - The artifact object to serialize.
 * @returns The temp file path and a function removing its directory.
 * @throws Propagates fs errors from mkdtemp/writeFileSync.
 */
function writeTempArtifact(artifact: Artifact): {
  path: string;
  cleanup: () => void;
} {
  const dir = mkdtempSync(path.join(tmpdir(), "home-page-"));
  const tempPath = path.join(dir, "artifact.json");
  writeFileSync(tempPath, JSON.stringify(artifact));
  return {
    path: tempPath,
    cleanup: () => rmSync(dir, { recursive: true, force: true }),
  };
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

describe("Home — dev artifact (next mode)", () => {
  it("renders Next fixtures, the date range, four rows in order and the line", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const element = await Home();
    const markup = renderToStaticMarkup(element)
      .replace(/<!--.*?-->/g, "")
      .replace(/<[^>]+>/g, "");
    expect(markup).toContain("2026-09-13 – 2026-09-14");
    const { container } = render(element);
    expect(container.querySelector("h1")?.textContent).toBe("Next fixtures");
    expect(rowMatchIds(container)).toEqual(["9101", "9102", "9103", "9104"]);
    expect(container.textContent ?? "").toContain(
      "Nothing is scheduled in the next 7 days.",
    );
  });

  it("has no Results section or result rows and keeps site-copy rules", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const { container } = render(await Home());
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).not.toContain("Results");
    expect(container.querySelector("[data-verdict]")).toBeNull();
    const hrefs = Array.from(container.querySelectorAll("a")).map((a) =>
      normalizeHref(a.getAttribute("href")),
    );
    expect(hrefs).not.toContain(normalizeHref(matchHref("9201")));
    expect(hrefs).not.toContain(normalizeHref(matchHref("9202")));
    const text = container.textContent ?? "";
    expect(text).not.toContain("Finished matches");
    expect(text).not.toContain("Retrospective");
    expect(text).not.toContain("retrospective");
    expect(text).not.toContain("Live forecast");
    expect(text).not.toContain("re-forecast");
    expect(text).not.toContain("updated model");
  });
});

describe("Home — window mode", () => {
  it("uses home.match_ids order and renders the This week heading", async () => {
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
        in_home_window: fixture.match_id === "9102" || fixture.match_id === "9101",
      })),
    };
    const temp = writeTempArtifact(artifact);
    try {
      process.env.PRESENTATION_ARTIFACT_PATH = temp.path;
      const { container } = render(await Home());
      expect(container.querySelector("h1")?.textContent).toBe("This week");
      expect(container.textContent ?? "").toContain(
        "Fixtures in the next 7 days.",
      );
      expect(rowMatchIds(container)).toEqual(["9102", "9101"]);
    } finally {
      temp.cleanup();
    }
  });

  it("uses the Next N days heading when window_days is not 7", async () => {
    const artifact: Artifact = {
      ...DEV,
      home: {
        ...DEV.home,
        mode: "window",
        window_days: 5,
        match_ids: ["9102", "9101"],
      },
    };
    const temp = writeTempArtifact(artifact);
    try {
      process.env.PRESENTATION_ARTIFACT_PATH = temp.path;
      const { container } = render(await Home());
      expect(container.querySelector("h1")?.textContent).toBe("Next 5 days");
    } finally {
      temp.cleanup();
    }
  });
});

describe("Home — off-season (empty mode)", () => {
  it("renders the empty state with Events and Past events links and no list", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/edge_off_season.json";
    const { container } = render(await Home());
    expect(container.querySelector("h1")?.textContent).toBe(
      "Upcoming fixtures",
    );
    const text = container.textContent ?? "";
    expect(text).toContain("No upcoming fixtures");
    expect(text).toContain(
      "No matches are scheduled right now. This is normal between " +
        "competitive stages; new fixtures appear here once they are " +
        "announced.",
    );
    const main = container.querySelector("main");
    expect(main?.querySelector("ul")).toBeNull();
    const hrefs = Array.from(main?.querySelectorAll("a") ?? []).map((a) =>
      normalizeHref(a.getAttribute("href")),
    );
    expect(hrefs).toContain(normalizeHref("/events/"));
    expect(hrefs).toContain(normalizeHref("/past/"));
  });
});
