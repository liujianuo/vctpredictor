// @vitest-environment happy-dom
// link-drift.test.tsx — P41b guard: every /match/ and /events/<key>/ link
// rendered on Home, Events, Past and every event page targets a param the
// static routes generate.

import { readFileSync } from "node:fs";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { Artifact } from "@/data/loadArtifact";
import { eventHref, matchHref } from "@/routes";

import EventPage, {
  generateStaticParams as eventStaticParams,
} from "./events/[eventKey]/page";
import EventsPage from "./events/page";
import { generateStaticParams as matchStaticParams } from "./match/[matchId]/page";
import Home from "./page";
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

/**
 * Strips one trailing slash from an href for comparison, preserving "/".
 *
 * @param href - The rendered href attribute.
 * @returns The href with one trailing slash removed, or the input unchanged.
 * @throws Nothing.
 */
function normalizeHref(href: string): string {
  if (href === "/") {
    return href;
  }
  return href.replace(/\/$/, "");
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

describe("P41b link drift guards", () => {
  it("every /match/ and /events/<key>/ link targets a generated param", async () => {
    const matchParams = new Set(
      (await matchStaticParams()).map((param) =>
        normalizeHref(matchHref(param.matchId)),
      ),
    );
    const eventParams = new Set(
      (await eventStaticParams()).map((param) =>
        normalizeHref(eventHref(param.eventKey)),
      ),
    );

    const containers: HTMLElement[] = [];
    containers.push(render(await Home()).container);
    cleanup();
    containers.push(render(await EventsPage()).container);
    cleanup();
    containers.push(render(await PastPage()).container);
    for (const event of DEV.events) {
      cleanup();
      containers.push(
        render(
          await EventPage({ params: Promise.resolve({ eventKey: event.key }) }),
        ).container,
      );
    }

    for (const container of containers) {
      for (const link of Array.from(container.querySelectorAll("a"))) {
        const raw = link.getAttribute("href");
        if (raw === null) {
          continue;
        }
        const href = normalizeHref(raw);
        if (href.startsWith("/match/")) {
          expect(matchParams.has(href)).toBe(true);
        } else if (
          href.startsWith("/events/") &&
          href !== normalizeHref("/events/")
        ) {
          expect(eventParams.has(href)).toBe(true);
        }
      }
    }
  });
});
