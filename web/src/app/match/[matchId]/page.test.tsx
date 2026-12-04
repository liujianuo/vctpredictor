// @vitest-environment happy-dom
// page.test.tsx — P15b route tests for the match detail page.
//
// The async Server Component page is not directly renderable by
// @testing-library/react (React's test renderer does not await a component
// that returns a Promise), so the DOM assertions target the extracted
// synchronous `MatchPageBody` instead, while the async pieces
// (`generateStaticParams`, `generateMetadata`, `findFixture` and the
// `notFound` path) are exercised directly. This is the documented decision
// 10 fallback in the task-075 plan.

import { readFileSync } from "node:fs";
import path from "node:path";

import { render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { FixtureList } from "@/components/fixtures";
import type { Artifact } from "@/data/loadArtifact";
import { matchHref } from "@/routes";

import MatchPage, {
  findFixture,
  generateMetadata,
  generateStaticParams,
  MatchPageBody,
  PLACEHOLDER_MATCH_ID,
} from "./page";

// The page calls notFound() for an id that is not in the artifact. Mock it
// to throw a sentinel so the rejection is observable; next/link does not
// import next/navigation, so this mock cannot disturb the rendered <Link>.
vi.mock("next/navigation", () => ({
  notFound: () => {
    throw new Error("NOT_FOUND_SENTINEL");
  },
}));

/** The six non-off-season corpus artifacts whose fixtures must all render. */
const CORPUS_FILES = [
  "dev_artifact.json",
  "edge_intervals_absent.json",
  "edge_low_coverage.json",
  "edge_stale_generated_at.json",
  "edge_unanimous_favourite.json",
  "edge_zero_backing.json",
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
 * Strips one trailing slash from an href for comparison (see the same
 * helper in the fixture-list tests: next/link drops the slash under Vitest
 * because `trailingSlash` config is not loaded there).
 *
 * @param href - The rendered href attribute, or null.
 * @returns The href with one trailing slash removed, or null unchanged.
 * @throws Nothing.
 */
function normalizeHref(href: string | null): string | null {
  return href === null ? null : href.replace(/\/$/, "");
}

const DEV = readArtifact("dev_artifact.json");

beforeEach(() => {
  process.env.PRESENTATION_DATA_SOURCE = "bundled";
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

afterEach(() => {
  delete process.env.PRESENTATION_DATA_SOURCE;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

describe("findFixture", () => {
  it("returns the fixture with the matching match_id", () => {
    expect(findFixture(DEV, "9101")).toBe(DEV.fixtures[0]);
  });

  it("returns undefined for an unknown id", () => {
    expect(findFixture(DEV, "999999")).toBeUndefined();
  });
});

describe("generateStaticParams", () => {
  it("lists the dev artifact's match_ids in artifact order", async () => {
    const params = await generateStaticParams();
    expect(params).toEqual(
      DEV.fixtures.map((fixture) => ({ matchId: fixture.match_id })),
    );
  });

  it("returns the single placeholder for the off-season artifact", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/edge_off_season.json";
    const params = await generateStaticParams();
    expect(params).toEqual([{ matchId: PLACEHOLDER_MATCH_ID }]);
  });
});

describe("generateMetadata", () => {
  it("returns a title naming both teams for a known id", async () => {
    const fixture = DEV.fixtures[0];
    const metadata = await generateMetadata({
      params: Promise.resolve({ matchId: fixture.match_id }),
    });
    expect(metadata.title).toContain(fixture.team_a.name);
    expect(metadata.title).toContain(fixture.team_b.name);
  });

  it("returns a generic title for an unknown id", async () => {
    const metadata = await generateMetadata({
      params: Promise.resolve({ matchId: PLACEHOLDER_MATCH_ID }),
    });
    expect(metadata.title).toContain("Match not found");
  });
});

describe("MatchPage — notFound path", () => {
  it("calls notFound for an unknown id and for the placeholder", async () => {
    await expect(
      MatchPage({ params: Promise.resolve({ matchId: "999999" }) }),
    ).rejects.toThrow("NOT_FOUND_SENTINEL");
    await expect(
      MatchPage({ params: Promise.resolve({ matchId: PLACEHOLDER_MATCH_ID }) }),
    ).rejects.toThrow("NOT_FOUND_SENTINEL");
  });
});

describe("MatchPageBody — structure", () => {
  it("renders every corpus fixture with one h1, back link, three h2 and one note", () => {
    for (const file of CORPUS_FILES) {
      const artifact = readArtifact(file);
      for (const fixture of artifact.fixtures) {
        const { container } = render(
          <MatchPageBody
            fixture={fixture}
            intervalsPresent={artifact.intervals_present}
            sampleCount={artifact.knobs.n_samples}
          />,
        );

        // Exactly one <h1>, naming both teams.
        const headings = container.querySelectorAll("h1");
        expect(headings).toHaveLength(1);
        const title = headings[0].textContent ?? "";
        expect(title).toContain(fixture.team_a.name);
        expect(title).toContain(fixture.team_b.name);

        // A back link to the fixture list.
        expect(container.querySelector('a[href="/"]')).not.toBeNull();

        // The page opts into headings: exactly three <h2>.
        expect(container.querySelectorAll("h2")).toHaveLength(3);

        // The composed view renders exactly one reconciliation note.
        expect(
          container.querySelectorAll("[data-reconciliation-note]"),
        ).toHaveLength(1);
      }
    }
  });
});

describe("MatchPageBody — fixture-list link drift guard", () => {
  // The links the fixture list renders must target exactly the ids this
  // route generates, so a list row and its detail page can never drift.
  it("renders every fixture-list href as matchHref of a generated param", async () => {
    const params = await generateStaticParams();
    const paramHrefs = new Set(
      params.map((param) => normalizeHref(matchHref(param.matchId))),
    );

    const { container } = render(<FixtureList fixtures={DEV.fixtures} />);
    const renderedHrefs = Array.from(container.querySelectorAll("a")).map(
      (link) => normalizeHref(link.getAttribute("href")),
    );

    expect(renderedHrefs).toHaveLength(DEV.fixtures.length);
    for (const href of renderedHrefs) {
      expect(paramHrefs.has(href)).toBe(true);
    }
  });
});
