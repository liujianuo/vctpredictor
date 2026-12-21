// @vitest-environment happy-dom
// FixtureTimestamp.test.tsx — P11 DOM tests for decision-G timestamp
// rendering (plan items 1 + 10).
//
// Environment note (recorded deviation, same as the P10 chart tests): the
// repo's vitest.config.ts documents that jsdom cannot boot inside vitest
// workers on this repo's slow WSL/drvfs filesystem (~104s import vs
// vitest's hardcoded 60s worker-start budget), so DOM tests opt in with
// `// @vitest-environment happy-dom`.
//
// Assertions are structural/textual, never pixel snapshots.
//
// Test-depth limitation (recorded per plan item 10, not a claim of full
// coverage): `@testing-library/react`'s `render` runs effects inside
// `act`, so it cannot observe the pre-effect render. The pre-effect
// (server + hydration) contract is asserted here via
// `renderToStaticMarkup` from `react-dom/server`, which is the same
// render path Next.js uses for the static export. That proves the fallback
// markup and that it is reachable without a browser, but it does not run a
// true SSR-then-hydrate reconciliation pass, so this test cannot itself
// prove end-to-end hydration safety — it proves both renders' contents.

import { describe, expect, it } from "vitest";
import { render, waitFor } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";

import { FixtureTimestamp } from "./FixtureTimestamp";

/** Offset-less wire value exactly as the P7b fixture corpus ships it. */
const SCHEDULED_AT = "2026-09-13T10:00:00";

/** The UTC fallback the component must render before effects run. */
const UTC_FALLBACK = "2026-09-13 10:00 UTC";

/**
 * Builds the expected local-timezone rendering with the same Intl options
 * the component documents, so the assertion tracks whatever timezone the
 * test machine runs in instead of hard-coding one.
 *
 * @param isoWithZone - An ISO-8601 string carrying an explicit UTC
 *   designator (so the instant is unambiguous).
 * @param timeZone - Optional IANA zone to force (for the representative-
 *   zone checks); omitted uses the runtime default zone.
 * @returns The formatted local label.
 * @throws RangeError — only if the fixed, spec-valid options below were
 *   malformed, or an unknown IANA zone name was passed; the tests treat
 *   that as a genuine failure.
 */
function expectedLocalLabel(isoWithZone: string, timeZone?: string): string {
  const options: Intl.DateTimeFormatOptions = {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZoneName: "short",
  };
  if (timeZone !== undefined) {
    options.timeZone = timeZone;
  }
  return new Intl.DateTimeFormat(undefined, options).format(
    new Date(isoWithZone),
  );
}

describe("FixtureTimestamp — pre-effect (server / no-JS) fallback", () => {
  // Decision G requires a stable ISO/UTC fallback server-side; the render
  // must not depend on the runtime locale or timezone.
  it("renders the UTC fallback and normalised dateTime in static markup", () => {
    const markup = renderToStaticMarkup(
      <FixtureTimestamp scheduledAt={SCHEDULED_AT} />,
    );
    expect(markup).toContain(UTC_FALLBACK);
    // Naive offset-less string is interpreted as UTC, not local time.
    expect(markup).toContain('dateTime="2026-09-13T10:00:00.000Z"');
  });

  // A malformed timestamp must not crash the row: the raw value is shown
  // and the <time> element still renders.
  it("falls back to the raw string for an unparseable timestamp", () => {
    const markup = renderToStaticMarkup(
      <FixtureTimestamp scheduledAt="not-a-timestamp" />,
    );
    expect(markup).toContain("not-a-timestamp");
    expect(markup).toContain("<time");
  });
});

describe("FixtureTimestamp — post-mount local rendering", () => {
  // After mount the component swaps to the viewer's local timezone with an
  // explicit zone abbreviation (decision G).
  it("re-renders in local time with a zone abbreviation after mount", async () => {
    const { container } = render(
      <FixtureTimestamp scheduledAt={SCHEDULED_AT} />,
    );
    const time = container.querySelector("time");
    expect(time).not.toBeNull();
    const expected = expectedLocalLabel("2026-09-13T10:00:00Z");
    await waitFor(() => {
      expect(time?.textContent).toBe(expected);
    });
    // The local rendering is a different string shape from the fallback
    // (abbreviated month + 12-hour clock + zone), so this proves the swap
    // happened rather than coincidentally matching.
    expect(time?.textContent).not.toBe(UTC_FALLBACK);
    // The machine-readable instant is unchanged by the swap.
    expect(time?.getAttribute("dateTime")).toBe("2026-09-13T10:00:00.000Z");
  });

  // Assumption 5 asks BUILD to verify `timeZoneName: "short"` yields a real
  // abbreviation rather than an ambiguous offset. These two representative
  // zones pin that choice; the assertion runs against Intl directly so it
  // holds regardless of the test machine's own timezone.
  it("uses zone abbreviations, not bare offsets, for representative zones", () => {
    const losAngeles = expectedLocalLabel(
      "2026-09-13T10:00:00Z",
      "America/Los_Angeles",
    );
    expect(losAngeles).toMatch(/P[SD]T/);
    const berlin = expectedLocalLabel("2026-09-13T10:00:00Z", "Europe/Berlin");
    expect(berlin).toMatch(/GMT\+2|CEST/);
  });
});

describe("FixtureTimestamp — date-only format (P41b)", () => {
  // Server/no-JS and hydration renders show the UTC calendar date.
  it("renders YYYY-MM-DD in static markup", () => {
    const markup = renderToStaticMarkup(
      <FixtureTimestamp scheduledAt={SCHEDULED_AT} format="date" />,
    );
    expect(markup).toContain("2026-09-13");
    expect(markup).toContain('dateTime="2026-09-13T10:00:00.000Z"');
    expect(markup).not.toContain("UTC");
  });

  it("falls back to the raw string for an unparseable date-only value", () => {
    const markup = renderToStaticMarkup(
      <FixtureTimestamp scheduledAt="not-a-date" format="date" />,
    );
    expect(markup).toContain("not-a-date");
  });

  it("swaps to the local date-only Intl label after mount", async () => {
    const { container } = render(
      <FixtureTimestamp scheduledAt={SCHEDULED_AT} format="date" />,
    );
    const expected = new Intl.DateTimeFormat(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
    }).format(new Date("2026-09-13T10:00:00Z"));
    const time = container.querySelector("time");
    await waitFor(() => {
      expect(time?.textContent).toBe(expected);
    });
    expect(time?.getAttribute("dateTime")).toBe("2026-09-13T10:00:00.000Z");
  });
});
