// @vitest-environment happy-dom
// page.test.tsx — P15b route tests for the match detail page.
//
// The default `MatchPage` Server Component is an async function, so the DOM
// assertions `await` it first and then render the synchronous JSX element it
// resolves to: `render(await MatchPage({ params: ... }))`. That exercises the
// page's own wiring (findFixture, the intervals_present/n_samples
// passthrough, and the headings opt-in), not just the extracted
// `MatchPageBody` (which the page still renders internally). The async
// pieces (`generateStaticParams`, `generateMetadata`, `findFixture`) are
// also exercised directly.

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { render } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { FixtureList } from "@/components/fixtures";
import { INTERVALS_ABSENT_NOTE } from "@/components/match-detail/EpistemicMapUncertainty";
import { ResultsList } from "@/components/results";
import type { Artifact } from "@/data/loadArtifact";
import { eventHref, matchHref } from "@/routes";

import MatchPage, {
  findFixture,
  findResult,
  generateMetadata,
  generateStaticParams,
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

describe("findResult", () => {
  it("returns the result with the matching match_id", () => {
    expect(findResult(DEV, "9201")).toBe(DEV.results[0]);
  });

  it("returns undefined for an unknown id", () => {
    expect(findResult(DEV, "999999")).toBeUndefined();
  });
});

describe("generateStaticParams", () => {
  it("lists the dev artifact's fixtures then results in artifact order", async () => {
    const params = await generateStaticParams();
    expect(params).toEqual([
      ...DEV.fixtures.map((fixture) => ({ matchId: fixture.match_id })),
      ...DEV.results.map((result) => ({ matchId: result.match_id })),
    ]);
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

  it("returns a result title for a completed match id", async () => {
    const metadata = await generateMetadata({
      params: Promise.resolve({ matchId: "9201" }),
    });
    expect(metadata.title).toBe(
      "Team Alpha vs Team Bravo — VCT 2026 EMEA — Stage 3 (result)",
    );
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

describe("MatchPage — default happy path", () => {
  it("renders every corpus fixture with one h1, back link, three h2 and one note", async () => {
    for (const file of CORPUS_FILES) {
      // The page reads its artifact via getArtifact(); point it at this
      // corpus file so findFixture + the passthrough wiring are exercised.
      process.env.PRESENTATION_ARTIFACT_PATH =
        `../tests/fixtures/presentation/${file}`;
      const artifact = readArtifact(file);
      for (const fixture of artifact.fixtures) {
        const { container } = render(
          await MatchPage({
            params: Promise.resolve({ matchId: fixture.match_id }),
          }),
        );

        // Exactly one <h1>, naming both teams.
        const headings = container.querySelectorAll("h1");
        expect(headings).toHaveLength(1);
        const title = headings[0].textContent ?? "";
        expect(title).toContain(fixture.team_a.name);
        expect(title).toContain(fixture.team_b.name);

        // A back link to the fixture's event page, named for the event.
        const backLink = Array.from(container.querySelectorAll("a")).find(
          (a) =>
            normalizeHref(a.getAttribute("href")) ===
            normalizeHref(eventHref(fixture.event_key)),
        );
        expect(backLink?.textContent).toBe(`← ${fixture.event}`);
        // The fixture page marks the Events tab as the current section.
        const current = container.querySelectorAll(
          'nav [aria-current="true"]',
        );
        expect(current).toHaveLength(1);
        expect(current[0].textContent).toBe("Events");

        // The page opts into headings: exactly three <h2>.
        expect(container.querySelectorAll("h2")).toHaveLength(3);

        // The composed view renders exactly one reconciliation note.
        expect(
          container.querySelectorAll("[data-reconciliation-note]"),
        ).toHaveLength(1);

        // Passthrough gate 1: artifact.intervals_present drives the Tier A
        // intervals-absent wording through the page, not just through the
        // body's prop.
        if (artifact.intervals_present) {
          expect(container.textContent ?? "").not.toContain(
            INTERVALS_ABSENT_NOTE,
          );
        } else {
          expect(container.textContent ?? "").toContain(
            INTERVALS_ABSENT_NOTE,
          );
        }

        // Passthrough gate 2: artifact.knobs.n_samples reaches the
        // reconciliation note's "averaged over … sampled vetos" clause.
        expect(
          container.querySelector("[data-reconciliation-note]")?.textContent,
        ).toContain(
          `averaged over ${artifact.knobs.n_samples} sampled vetos`,
        );
      }
    }
  });

  it("passes a non-default knobs.n_samples through the page", async () => {
    // Every committed corpus artifact uses n_samples = 30, so the gate
    // above cannot catch a hard-coded 30 in the page. Write a temp copy
    // with a distinct value to prove the page reads the real knob.
    const dir = mkdtempSync(path.join(tmpdir(), "match-page-"));
    const tempPath = path.join(dir, "dev_artifact.json");
    const altered = { ...DEV, knobs: { ...DEV.knobs, n_samples: 17 } };
    writeFileSync(tempPath, JSON.stringify(altered));
    try {
      process.env.PRESENTATION_ARTIFACT_PATH = tempPath;
      const fixture = DEV.fixtures[0];
      const { container } = render(
        await MatchPage({
          params: Promise.resolve({ matchId: fixture.match_id }),
        }),
      );
      expect(
        container.querySelector("[data-reconciliation-note]")?.textContent,
      ).toContain("averaged over 17 sampled vetos");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("MatchPage — Bo5 caveat in the server markup (P19)", () => {
  it("renders the caveat for a flagged fixture and not for an unflagged one", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";

    // 9102 is Bo5 / bo5_unvalidated true; 9101 is Bo3 / false.
    const flagged = renderToStaticMarkup(
      await MatchPage({ params: Promise.resolve({ matchId: "9102" }) }),
    );
    expect(flagged).toContain("data-bo5-caveat");

    const unflagged = renderToStaticMarkup(
      await MatchPage({ params: Promise.resolve({ matchId: "9101" }) }),
    );
    expect(unflagged).not.toContain("data-bo5-caveat");
  });
});

describe("MatchPage — narrative in the server markup (P20)", () => {
  it("renders the fixture's narrative text in the static markup", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";

    const markup = renderToStaticMarkup(
      await MatchPage({ params: Promise.resolve({ matchId: "9101" }) }),
    );
    expect(markup).toContain("data-narrative");
    expect(markup).toContain("Team Alpha is favoured at 55%.");
  });
});

describe("MatchPage — result pages (P34)", () => {
  it("renders 9201 with one h1, its event back link and five h2s", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const { container } = render(
      await MatchPage({ params: Promise.resolve({ matchId: "9201" }) }),
    );
    expect(container.querySelectorAll("h1")).toHaveLength(1);
    const backLink = Array.from(container.querySelectorAll("a")).find(
      (a) =>
        normalizeHref(a.getAttribute("href")) ===
        normalizeHref(eventHref("9301")),
    );
    expect(backLink?.textContent).toBe("← VCT 2026 EMEA — Stage 3");
    const current = container.querySelectorAll('nav [aria-current="true"]');
    expect(current).toHaveLength(1);
    expect(current[0].textContent).toBe("Events");
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual([
      "Result",
      "Prediction vs result",
      "Series score",
      "Veto",
      "Maps",
    ]);
  });

  it("renders the Forecast h2 for 9202 with its completed-event back link", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const { container } = render(
      await MatchPage({ params: Promise.resolve({ matchId: "9202" }) }),
    );
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual(["Result", "Forecast"]);
    const backLink = Array.from(container.querySelectorAll("a")).find(
      (a) =>
        normalizeHref(a.getAttribute("href")) ===
        normalizeHref(eventHref("9300")),
    );
    expect(backLink?.textContent).toBe("← VCT 2026 EMEA — Stage 2");
    const current = container.querySelectorAll('nav [aria-current="true"]');
    expect(current).toHaveLength(1);
    expect(current[0].textContent).toBe("Past events");
  });

  it("renders both v7 badges on a fixture page and the backing badge on a result page", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const fixtureRender = render(
      await MatchPage({ params: Promise.resolve({ matchId: "9101" }) }),
    );
    expect(
      fixtureRender.container.querySelector('[data-data-backing="solid"]')
        ?.textContent,
    ).toBe("Solid history");
    expect(fixtureRender.container.textContent ?? "").toContain(
      "Both teams have at least 20 completed maps",
    );
    expect(
      fixtureRender.container.querySelector('[data-veto-impact="high"]'),
    ).not.toBeNull();
    expect(fixtureRender.container.textContent ?? "").toContain(
      "Veto impact: high",
    );

    const resultRender = render(
      await MatchPage({ params: Promise.resolve({ matchId: "9201" }) }),
    );
    expect(
      resultRender.container.querySelector('[data-data-backing="solid"]')
        ?.textContent,
    ).toBe("Solid history");
    expect(resultRender.container.textContent ?? "").toContain(
      "Both teams have at least 20 completed maps",
    );
    expect(
      resultRender.container.querySelector("[data-veto-impact]"),
    ).toBeNull();
  });

  it("renders data-actual-score in the server markup of 9201", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const markup = renderToStaticMarkup(
      await MatchPage({ params: Promise.resolve({ matchId: "9201" }) }),
    );
    expect(markup).toContain("data-actual-score");
  });
});

describe("fixture-list link drift guard", () => {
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

describe("results-list link drift guard", () => {
  // The links the results list renders must target exactly the ids this
  // route generates, so a result row and its detail page can never drift.
  it("renders every ResultsList href as matchHref of a generated param", async () => {
    const params = await generateStaticParams();
    const paramHrefs = new Set(
      params.map((param) => normalizeHref(matchHref(param.matchId))),
    );

    const { container } = render(<ResultsList results={DEV.results} />);
    const renderedHrefs = Array.from(container.querySelectorAll("a")).map(
      (link) => normalizeHref(link.getAttribute("href")),
    );

    expect(renderedHrefs).toHaveLength(DEV.results.length);
    for (const href of renderedHrefs) {
      expect(paramHrefs.has(href)).toBe(true);
    }
  });
});
