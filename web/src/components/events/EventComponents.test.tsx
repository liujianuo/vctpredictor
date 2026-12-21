// @vitest-environment happy-dom
// EventComponents.test.tsx — P41b event metadata and section tests backed
// by the committed dev artifact corpus.

import { readFileSync } from "node:fs";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { Artifact, EventSummary } from "@/data/loadArtifact";
import { eventHref } from "@/routes";

import { EventMeta } from "./EventMeta";
import { EventSection } from "./EventSection";
import { PastEventSection, PAST_EVENT_PREVIEW } from "./PastEventSection";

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
 * Strips one trailing slash from an href for comparison.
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
const EVENT_9301 = DEV.events[0];
const EVENT_MASTERS = DEV.events[1];
const EVENT_9300 = DEV.events[2];

afterEach(() => {
  cleanup();
});

describe("EventMeta", () => {
  it("renders region, date range, fixture count and result count", () => {
    const { container } = render(<EventMeta event={EVENT_9301} />);
    const text = container.textContent ?? "";
    expect(text).toContain("EMEA");
    expect(text).toContain("3 fixtures");
    expect(text).toContain("1 result");
    expect(text.split(" · ").length).toBeGreaterThanOrEqual(4);
  });

  it("skips a null region and omits a zero result count", () => {
    const { container } = render(<EventMeta event={EVENT_MASTERS} />);
    const text = container.textContent ?? "";
    expect(text).not.toContain("null");
    expect(text).not.toContain("0 results");
    expect(text).toContain("1 fixture");
    expect(text.split(" · ").length).toBe(2);
  });

  it("omits a zero fixture count on completed events", () => {
    const event: EventSummary = {
      ...EVENT_9300,
      n_fixtures: 0,
      n_results: 34,
    };
    const { container } = render(<EventMeta event={event} />);
    const text = container.textContent ?? "";
    expect(text).not.toContain("fixture");
    expect(text).toContain("34 results");
  });

  it("still shows the fixture count on fixtures-only events", () => {
    const event: EventSummary = { ...EVENT_MASTERS, n_results: 0 };
    const { container } = render(<EventMeta event={event} />);
    expect(container.textContent ?? "").toContain("1 fixture");
  });

  it("prepends the status word when showStatus is true", () => {
    const { container } = render(
      <EventMeta event={EVENT_9301} showStatus />,
    );
    expect(container.textContent ?? "").toMatch(/^Current · EMEA/);
  });
});

describe("EventSection", () => {
  it("renders the event link heading and fixture rows without event text", () => {
    const { container } = render(
      <EventSection artifact={DEV} event={EVENT_9301} />,
    );
    const link = container.querySelector("h3 a");
    expect(normalizeHref(link?.getAttribute("href"))).toBe(
      normalizeHref(eventHref("9301")),
    );
    const list = container.querySelector("ul");
    expect(list?.querySelectorAll("li")).toHaveLength(3);
    expect(list?.textContent).not.toContain("VCT 2026 EMEA — Stage 3");
    expect(list?.textContent).toContain("Bo3");
  });

  it("shows the no-fixtures line when n_fixtures is zero", () => {
    const event: EventSummary = { ...EVENT_9301, n_fixtures: 0 };
    const { container } = render(
      <EventSection artifact={DEV} event={event} />,
    );
    expect(container.textContent).toContain("No fixtures listed yet.");
    expect(container.querySelector("ul")).toBeNull();
  });
});

describe("PastEventSection", () => {
  it("caps the preview at five results and links All N results when more", () => {
    const baseResult = DEV.results[1];
    const results = Array.from({ length: 7 }, (_, i) => ({
      ...structuredClone(baseResult),
      match_id: `x${i + 1}`,
      event_key: EVENT_9300.key,
    }));
    const event: EventSummary = { ...EVENT_9300, n_results: 7 };
    const artifact: Artifact = { ...DEV, results };
    const { container } = render(
      <PastEventSection artifact={artifact} event={event} />,
    );
    expect(container.querySelectorAll("ul li")).toHaveLength(
      PAST_EVENT_PREVIEW,
    );
    const links = Array.from(container.querySelectorAll("a"));
    const allLink = links.find((a) =>
      (a.textContent ?? "").includes("All 7 results"),
    );
    expect(allLink).not.toBeNull();
    expect(normalizeHref(allLink?.getAttribute("href"))).toBe(
      normalizeHref(eventHref(event.key)),
    );
  });

  it("omits the All N results link at exactly five results", () => {
    const baseResult = DEV.results[1];
    const results = Array.from({ length: 5 }, (_, i) => ({
      ...structuredClone(baseResult),
      match_id: `y${i + 1}`,
      event_key: EVENT_9300.key,
    }));
    const event: EventSummary = { ...EVENT_9300, n_results: 5 };
    const artifact: Artifact = { ...DEV, results };
    const { container } = render(
      <PastEventSection artifact={artifact} event={event} />,
    );
    expect(container.querySelectorAll("ul li")).toHaveLength(5);
    expect(container.textContent).not.toContain("All 5 results");
  });
});
