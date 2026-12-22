// @vitest-environment happy-dom
// EventComponents.test.tsx — P41b/P45 event metadata and compact event
// list tests backed by the committed dev artifact corpus.

import { readFileSync } from "node:fs";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { Artifact, EventSummary } from "@/data/loadArtifact";
import { eventHref } from "@/routes";

import { EventList } from "./EventList";
import { EventMeta } from "./EventMeta";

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

describe("EventList", () => {
  it("renders rows in the given order", () => {
    const { container } = render(
      <EventList
        events={[EVENT_9301, EVENT_MASTERS]}
        headingLevel="h3"
      />,
    );
    const rows = Array.from(container.querySelectorAll("li"));
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent).toContain(EVENT_9301.name);
    expect(rows[1].textContent).toContain(EVENT_MASTERS.name);
  });

  it("uses the requested heading level with eventHref links", () => {
    const h3 = render(
      <EventList
        events={[EVENT_9301, EVENT_MASTERS]}
        headingLevel="h3"
      />,
    );
    const h3Links = Array.from(h3.container.querySelectorAll("h3 a"));
    expect(h3Links).toHaveLength(2);
    expect(
      h3Links.map((a) => normalizeHref(a.getAttribute("href"))),
    ).toEqual([
      normalizeHref(eventHref(EVENT_9301.key)),
      normalizeHref(eventHref(EVENT_MASTERS.key)),
    ]);
    cleanup();
    const h2 = render(
      <EventList events={[EVENT_9300]} headingLevel="h2" />,
    );
    const h2Links = Array.from(h2.container.querySelectorAll("h2 a"));
    expect(h2Links).toHaveLength(1);
    expect(normalizeHref(h2Links[0].getAttribute("href"))).toBe(
      normalizeHref(eventHref(EVENT_9300.key)),
    );
  });

  it("renders each row's EventMeta text", () => {
    const { container } = render(
      <EventList
        events={[EVENT_9301, EVENT_MASTERS]}
        headingLevel="h3"
      />,
    );
    const rows = Array.from(container.querySelectorAll("li"));
    expect(rows[0].textContent ?? "").toContain("EMEA");
    expect(rows[0].textContent ?? "").toContain("3 fixtures");
    expect(rows[0].textContent ?? "").toContain("1 result");
    expect(rows[1].textContent ?? "").not.toContain("EMEA");
    expect(rows[1].textContent ?? "").toContain("1 fixture");
  });

  it("renders nothing for an empty event array", () => {
    const { container } = render(
      <EventList events={[]} headingLevel="h2" />,
    );
    expect(container.innerHTML).toBe("");
  });

  it("contains no match links", () => {
    const { container } = render(
      <EventList
        events={[EVENT_9301, EVENT_MASTERS]}
        headingLevel="h3"
      />,
    );
    const matchLinks = Array.from(container.querySelectorAll("a"))
      .map((a) => a.getAttribute("href") ?? "")
      .filter((href) => href.startsWith("/match/"));
    expect(matchLinks).toEqual([]);
  });
});
