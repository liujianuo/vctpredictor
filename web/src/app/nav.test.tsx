// @vitest-environment happy-dom
// nav.test.tsx — P41b navigation table: every route marks exactly the
// expected tab with the expected aria-current value (or none for 404).

import { readFileSync } from "node:fs";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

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

interface NavCase {
  /** Human-readable route label for the test title. */
  route: string;
  /** Renders the route and returns its rendered container. */
  renderRoute: () => Promise<HTMLElement>;
  /** Expected active tab text, or null when no tab is current. */
  tab: string | null;
  /** Expected aria-current value, or null when none is present. */
  current: "page" | "true" | null;
}

const CASES: NavCase[] = [
  {
    route: "/",
    renderRoute: async () => render(await Home()).container,
    tab: "Home",
    current: "page",
  },
  {
    route: "/events/",
    renderRoute: async () => render(await EventsPage()).container,
    tab: "Events",
    current: "page",
  },
  {
    route: "/past/",
    renderRoute: async () => render(await PastPage()).container,
    tab: "Past events",
    current: "page",
  },
  {
    route: "/methodology/",
    renderRoute: async () => render(await MethodologyPage()).container,
    tab: "Methodology",
    current: "page",
  },
  {
    route: "/events/9301/",
    renderRoute: async () =>
      render(
        await EventPage({ params: Promise.resolve({ eventKey: "9301" }) }),
      ).container,
    tab: "Events",
    current: "true",
  },
  {
    route: "/events/9300/",
    renderRoute: async () =>
      render(
        await EventPage({ params: Promise.resolve({ eventKey: "9300" }) }),
      ).container,
    tab: "Past events",
    current: "true",
  },
  {
    route: "/match/9101/",
    renderRoute: async () =>
      render(
        await MatchPage({ params: Promise.resolve({ matchId: "9101" }) }),
      ).container,
    tab: "Events",
    current: "true",
  },
  {
    route: "/match/9201/",
    renderRoute: async () =>
      render(
        await MatchPage({ params: Promise.resolve({ matchId: "9201" }) }),
      ).container,
    tab: "Events",
    current: "true",
  },
  {
    route: "/match/9202/",
    renderRoute: async () =>
      render(
        await MatchPage({ params: Promise.resolve({ matchId: "9202" }) }),
      ).container,
    tab: "Past events",
    current: "true",
  },
  {
    route: "404",
    renderRoute: async () => render(<NotFound />).container,
    tab: null,
    current: null,
  },
];

describe("site navigation aria-current table", () => {
  it.each(CASES)(
    "$route marks $tab with aria-current=$current",
    async ({ renderRoute, tab, current }) => {
      const container = await renderRoute();
      const marked = container.querySelectorAll("[aria-current]");
      if (tab === null) {
        expect(marked).toHaveLength(0);
        return;
      }
      expect(marked).toHaveLength(1);
      expect(marked[0].textContent).toBe(tab);
      expect(marked[0].getAttribute("aria-current")).toBe(current);
    },
  );

  it("the dev artifact has the event keys the table uses", () => {
    expect(DEV.events.map((e) => e.key)).toContain("9301");
    expect(DEV.events.map((e) => e.key)).toContain("9300");
  });
});
