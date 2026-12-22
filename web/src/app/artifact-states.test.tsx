// @vitest-environment happy-dom
// artifact-states.test.tsx — P16 every-screen artifact-state tests
// (plan item 6).
//
// Renders the REAL page entry points (`await Home()` and `await MatchPage(...)`)
// with `PRESENTATION_ARTIFACT_PATH` pointed at a committed corpus fixture, and
// checks the three whole-artifact states at once across every screen:
//   1. a stale `generated_at` shows the banner everywhere (list + every match
//      page), and a fresh one shows it nowhere;
//   2. `intervals_present` drives whiskers and the absence note identically on
//      every screen;
//   3. a missing or schema-invalid artifact rethrows the typed loader error
//      from every page-level entry point, and no `error.tsx` /
//      `global-error.tsx` exists to swallow it.
//
// Environment note: jsdom cannot boot inside vitest workers on this repo's
// WSL/drvfs filesystem, so these DOM tests opt in with `// @vitest-environment
// happy-dom`. Time is controlled with `vi.useFakeTimers({ toFake: ["Date"] })`
// so no assertion reads the real wall clock (the committed dev artifact is
// already > 14 days old against the real date).

import {
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { fireEvent, render } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { INTERVALS_ABSENT_NOTE } from "@/components/match-detail/EpistemicMapUncertainty";
import {
  ArtifactLoadError,
  ArtifactValidationError,
  type Artifact,
} from "@/data/loadArtifact";
import { parseNaiveUtc } from "@/time";

import EventPage, {
  generateStaticParams as eventStaticParams,
} from "./events/[eventKey]/page";
import EventsPage from "./events/page";
import Home from "./page";
import MatchPage, {
  generateMetadata,
  generateStaticParams,
} from "./match/[matchId]/page";
import PastPage from "./past/page";

/** Milliseconds per day, for shifting the controlled clock. */
const MS_PER_DAY = 24 * 60 * 60 * 1000;

/** The three corpus artifacts whose staleness the banner must reflect. */
const STALE_FILES = [
  "edge_stale_generated_at.json",
  "dev_artifact.json",
  "edge_off_season.json",
];

/**
 * Reads one committed presentation fixture from the repo-root corpus.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact cast to `Artifact`.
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
 * Sets the fake clock to `generatedAt` plus `days` days. Used by every
 * staleness assertion so the result never depends on the real wall clock.
 *
 * @param generatedAt - The artifact's `generated_at` wire value (read as UTC).
 * @param days - Whole days to add (negative shifts into the past).
 * @returns Nothing.
 * @throws Error — when `generatedAt` cannot be parsed (a genuine test bug).
 */
function setClock(generatedAt: string, days: number): void {
  const instant = parseNaiveUtc(generatedAt);
  if (instant === null) {
    throw new Error(`unparseable generated_at in test: ${generatedAt}`);
  }
  vi.setSystemTime(instant.getTime() + days * MS_PER_DAY);
}

/**
 * Counts non-overlapping occurrences of `needle` in `haystack`.
 *
 * @param haystack - The text to search.
 * @param needle - The exact substring to count.
 * @returns The occurrence count (0 for an empty needle).
 * @throws Nothing.
 */
function countOccurrences(haystack: string, needle: string): number {
  if (needle === "") {
    return 0;
  }
  return haystack.split(needle).length - 1;
}

/**
 * Expands every ranked-veto row in a rendered match page by clicking each
 * "Show detail" toggle, so Tier C whiskers (which render only inside expanded
 * rows) are counted rather than trivially absent.
 *
 * @param container - The rendered page container.
 * @returns Nothing.
 * @throws Nothing.
 */
function expandAllVetoRows(container: HTMLElement): void {
  const buttons = Array.from(container.querySelectorAll("button")).filter(
    (button) => button.textContent === "Show detail",
  );
  for (const button of buttons) {
    fireEvent.click(button);
  }
}

/**
 * Recursively lists every file under a directory (for the no-error-boundary
 * check).
 *
 * @param dir - The directory to walk.
 * @returns The absolute paths of every file beneath `dir`.
 * @throws Propagates fs errors from `readdirSync` on an unreadable path.
 */
function listFiles(dir: string): string[] {
  const results: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...listFiles(full));
    } else {
      results.push(full);
    }
  }
  return results;
}

beforeEach(() => {
  process.env.PRESENTATION_DATA_SOURCE = "bundled";
  delete process.env.PRESENTATION_ARTIFACT_PATH;
  vi.useFakeTimers({ toFake: ["Date"] });
  // A fresh default so the intervals/missing tests don't render a banner
  // (each staleness test overrides this explicitly).
  vi.setSystemTime(new Date("2026-09-02T00:00:00Z"));
});

afterEach(() => {
  delete process.env.PRESENTATION_DATA_SOURCE;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
  vi.useRealTimers();
});

describe("stale artifact banner", () => {
  it("shows the banner on the list and every match page when stale", async () => {
    for (const file of STALE_FILES) {
      const artifact = readArtifact(file);
      setArtifact(file);
      setClock(artifact.generated_at, 15);

      const list = render(await Home());
      expect(
        list.container.querySelector("[data-stale-artifact-banner]"),
      ).not.toBeNull();
      expect(
        list.container.querySelector("main")?.firstElementChild?.hasAttribute(
          "data-stale-artifact-banner",
        ),
      ).toBe(true);

      const events = render(await EventsPage());
      expect(
        events.container.querySelector("[data-stale-artifact-banner]"),
      ).not.toBeNull();
      const past = render(await PastPage());
      expect(
        past.container.querySelector("[data-stale-artifact-banner]"),
      ).not.toBeNull();
      if (artifact.events.length > 0) {
        const eventPage = render(
          await EventPage({
            params: Promise.resolve({ eventKey: artifact.events[0].key }),
          }),
        );
        expect(
          eventPage.container.querySelector("[data-stale-artifact-banner]"),
        ).not.toBeNull();
      }

      for (const fixture of artifact.fixtures) {
        const page = render(
          await MatchPage({
            params: Promise.resolve({ matchId: fixture.match_id }),
          }),
        );
        expect(
          page.container.querySelector("[data-stale-artifact-banner]"),
        ).not.toBeNull();
      }
    }
  });

  it("shows no banner anywhere when the artifact is fresh", async () => {
    for (const file of STALE_FILES) {
      const artifact = readArtifact(file);
      setArtifact(file);
      setClock(artifact.generated_at, 1);

      const list = render(await Home());
      expect(
        list.container.querySelector("[data-stale-artifact-banner]"),
      ).toBeNull();
      const events = render(await EventsPage());
      expect(
        events.container.querySelector("[data-stale-artifact-banner]"),
      ).toBeNull();
      const past = render(await PastPage());
      expect(
        past.container.querySelector("[data-stale-artifact-banner]"),
      ).toBeNull();
      if (artifact.events.length > 0) {
        const eventPage = render(
          await EventPage({
            params: Promise.resolve({ eventKey: artifact.events[0].key }),
          }),
        );
        expect(
          eventPage.container.querySelector("[data-stale-artifact-banner]"),
        ).toBeNull();
      }

      for (const fixture of artifact.fixtures) {
        const page = render(
          await MatchPage({
            params: Promise.resolve({ matchId: fixture.match_id }),
          }),
        );
        expect(
          page.container.querySelector("[data-stale-artifact-banner]"),
        ).toBeNull();
      }
    }
  });
});

describe("freshness line (P25)", () => {
  it("is present in the server markup of the list and a match page", async () => {
    const artifact = readArtifact("dev_artifact.json");
    setArtifact("dev_artifact.json");
    setClock(artifact.generated_at, 1);

    const listMarkup = renderToStaticMarkup(await Home());
    expect(listMarkup).toContain("data-freshness-line");
    expect(listMarkup).toContain("2026-09-01 00:00");

    const fixture = artifact.fixtures[0];
    const pageMarkup = renderToStaticMarkup(
      await MatchPage({
        params: Promise.resolve({ matchId: fixture.match_id }),
      }),
    );
    expect(pageMarkup).toContain("data-freshness-line");
    expect(pageMarkup).toContain("2026-09-01 00:00");
  });
});

describe("Bo5 marker in the list (P19)", () => {
  it("marks exactly the two flagged dev fixtures in the server markup", async () => {
    const artifact = readArtifact("dev_artifact.json");
    setArtifact("dev_artifact.json");
    setClock(artifact.generated_at, 1);

    const markup = renderToStaticMarkup(await Home());
    expect(markup.split("data-bo5-marker").length - 1).toBe(2);
  });
});

describe("intervals_present switch across every screen", () => {
  // The two sides of D5: dev_artifact (true) and edge_intervals_absent
  // (false). The corpus consistency guard (interval-consistency.test.ts) has
  // already proven the flag agrees with the interval vectors, so a screen
  // that disagrees here is a component bug, not an export bug.
  const CASES = [
    { file: "dev_artifact.json", present: true },
    { file: "edge_intervals_absent.json", present: false },
  ];

  it("applies the switch identically on the list and every match page", async () => {
    for (const { file, present } of CASES) {
      const artifact = readArtifact(file);
      setArtifact(file);
      setClock(artifact.generated_at, 1);

      // The fixture list draws no intervals and no absence note, regardless
      // of the flag.
      const list = render(await Home());
      expect(
        list.container.querySelectorAll("[data-interval-whiskers]"),
      ).toHaveLength(0);
      expect(
        countOccurrences(list.container.textContent ?? "", INTERVALS_ABSENT_NOTE),
      ).toBe(0);

      for (const fixture of artifact.fixtures) {
        const page = render(
          await MatchPage({
            params: Promise.resolve({ matchId: fixture.match_id }),
          }),
        );
        expandAllVetoRows(page.container);

        const whiskerCount = page.container.querySelectorAll(
          "[data-interval-whiskers]",
        ).length;
        if (present) {
          expect(whiskerCount).toBeGreaterThanOrEqual(1);
        } else {
          expect(whiskerCount).toBe(0);
        }

        const rangeCount = page.container.querySelectorAll(
          "[data-outcome-range]",
        ).length;
        if (present) {
          expect(rangeCount).toBeGreaterThanOrEqual(1);
        } else {
          expect(rangeCount).toBe(0);
        }
        expect(
          page.container.querySelectorAll("[data-map-outcome]").length,
        ).toBeGreaterThanOrEqual(1);

        const noteCount = countOccurrences(
          page.container.textContent ?? "",
          INTERVALS_ABSENT_NOTE,
        );
        expect(noteCount).toBe(present ? 0 : 1);
      }
    }
  });
});

describe("missing or invalid artifact", () => {
  it("rethrows ArtifactLoadError from every entry point for a missing file", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH = "/nonexistent/predictions.json";

    await expect(Home()).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(EventsPage()).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(PastPage()).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(
      EventPage({ params: Promise.resolve({ eventKey: "9301" }) }),
    ).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(eventStaticParams()).rejects.toBeInstanceOf(
      ArtifactLoadError,
    );
    await expect(
      MatchPage({ params: Promise.resolve({ matchId: "9101" }) }),
    ).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(generateStaticParams()).rejects.toBeInstanceOf(
      ArtifactLoadError,
    );
    await expect(
      generateMetadata({ params: Promise.resolve({ matchId: "9101" }) }),
    ).rejects.toBeInstanceOf(ArtifactLoadError);
  });

  it("rethrows ArtifactValidationError from every entry point for a schema-invalid copy", async () => {
    const dir = mkdtempSync(path.join(tmpdir(), "artifact-states-"));
    const tempPath = path.join(dir, "predictions.json");
    const dev = readArtifact("dev_artifact.json");
    // Delete a required field (generated_at) so ajv rejects the copy.
    const invalid: Partial<Artifact> = { ...dev };
    delete invalid.generated_at;
    writeFileSync(tempPath, JSON.stringify(invalid));
    try {
      process.env.PRESENTATION_ARTIFACT_PATH = tempPath;

      await expect(Home()).rejects.toBeInstanceOf(ArtifactValidationError);
      await expect(EventsPage()).rejects.toBeInstanceOf(
        ArtifactValidationError,
      );
      await expect(PastPage()).rejects.toBeInstanceOf(ArtifactValidationError);
      await expect(
        EventPage({ params: Promise.resolve({ eventKey: "9301" }) }),
      ).rejects.toBeInstanceOf(ArtifactValidationError);
      await expect(eventStaticParams()).rejects.toBeInstanceOf(
        ArtifactValidationError,
      );
      await expect(
        MatchPage({ params: Promise.resolve({ matchId: "9101" }) }),
      ).rejects.toBeInstanceOf(ArtifactValidationError);
      await expect(generateStaticParams()).rejects.toBeInstanceOf(
        ArtifactValidationError,
      );
      await expect(
        generateMetadata({ params: Promise.resolve({ matchId: "9101" }) }),
      ).rejects.toBeInstanceOf(ArtifactValidationError);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("leaves no error.tsx or global-error.tsx boundary under src/app", () => {
    const appDir = path.join(process.cwd(), "src", "app");
    const errorBoundaries = listFiles(appDir).filter((file) => {
      const base = path.basename(file);
      return base === "error.tsx" || base === "global-error.tsx";
    });
    expect(errorBoundaries).toEqual([]);
  });
});
