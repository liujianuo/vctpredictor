// @vitest-environment happy-dom
// not-found.test.tsx — P25/P41b designed 404 page tests.

import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import NotFound, { metadata } from "./not-found";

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

describe("NotFound", () => {
  it("renders the heading, explanation and both links inside the header", () => {
    const { container } = render(<NotFound />);
    expect(container.querySelector("h1")?.textContent).toBe("Page not found");
    expect(container.textContent ?? "").toContain(
      "This page is not part of the current fixtures, events or results. " +
        "Matches and events leave the site as the schedule moves on.",
    );
    const links = Array.from(container.querySelectorAll("a"));
    const fixturesLink = links.find(
      (a) => a.textContent === "See upcoming fixtures",
    );
    const eventsLink = links.find((a) => a.textContent === "Browse events");
    expect(normalizeHref(fixturesLink?.getAttribute("href"))).toBe("/");
    expect(normalizeHref(eventsLink?.getAttribute("href"))).toBe("/events");
    expect(
      container.querySelector('nav[aria-label="Main"]'),
    ).not.toBeNull();
  });

  it("marks no tab current and renders no artifact notices", () => {
    const { container } = render(<NotFound />);
    expect(container.querySelector("[aria-current]")).toBeNull();
    expect(
      container.querySelector(
        "[data-freshness-line], [data-stale-artifact-banner]",
      ),
    ).toBeNull();
  });

  it("sets the Page not found metadata title", () => {
    expect(metadata.title).toBe("Page not found — VCT Predictor");
  });
});
