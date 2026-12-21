// @vitest-environment happy-dom
// page.test.tsx — P41b Past events index tests.

import { cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { eventHref, matchHref } from "@/routes";

import PastPage from "./page";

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

beforeEach(() => {
  process.env.PRESENTATION_DATA_SOURCE = "bundled";
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

afterEach(() => {
  cleanup();
  delete process.env.PRESENTATION_DATA_SOURCE;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

describe("Past events page — dev artifact", () => {
  it("lists only the completed event with its result and event link", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const { container } = render(await PastPage());
    expect(container.querySelector("h1")?.textContent).toBe("Past events");
    const h2Links = Array.from(container.querySelectorAll("h2 a"));
    expect(h2Links.map((a) => a.textContent)).toEqual([
      "VCT 2026 EMEA — Stage 2",
    ]);
    expect(normalizeHref(h2Links[0].getAttribute("href"))).toBe(
      normalizeHref(eventHref("9300")),
    );
    const matchLinks = Array.from(container.querySelectorAll("a"))
      .map((a) => normalizeHref(a.getAttribute("href")))
      .filter((href) => (href ?? "").startsWith("/match/"));
    expect(matchLinks).toEqual([normalizeHref(matchHref("9202"))]);
    const section = container.querySelector("h2")?.closest("section");
    expect(section?.querySelectorAll("ul li")).toHaveLength(1);
  });

  it("shows the intro copy and the past-forecasts link", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const { container } = render(await PastPage());
    const text = container.textContent ?? "";
    expect(text).toContain(
      "Finished matches, each shown with the forecast the model made " +
        "before it was played.",
    );
    const links = Array.from(container.querySelectorAll("a"));
    const pastForecasts = links.find(
      (a) => a.textContent === "How past forecasts were made",
    );
    expect(pastForecasts).not.toBeUndefined();
    const href = pastForecasts?.getAttribute("href") ?? "";
    expect(href).toContain("/methodology");
    expect(href).toContain("#past-forecasts");
  });
});

describe("Past events page — off-season artifact", () => {
  it("shows No past events yet", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/edge_off_season.json";
    const { container } = render(await PastPage());
    expect(container.textContent ?? "").toContain("No past events yet.");
  });
});
