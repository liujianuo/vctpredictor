// FreshnessLine.test.tsx — P25 unit tests for the always-visible
// freshness line (plan item 7).
//
// The line is a Server Component, so these tests render it with
// renderToStaticMarkup (the same path the static export uses), proving
// the freshness text is in the server HTML with no hydration needed.

import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";

import { FreshnessLine } from "./FreshnessLine";

describe("FreshnessLine", () => {
  it("renders the formatted UTC date-time in a <time> element", () => {
    const markup = renderToStaticMarkup(
      <FreshnessLine generatedAt="2026-09-01T06:42:00" />,
    );
    expect(markup).toContain("data-freshness-line");
    expect(markup).toContain("2026-09-01 06:42");
    expect(markup).toContain('dateTime="2026-09-01T06:42:00.000Z"');
    expect(markup).toContain("Predictions generated");
    expect(markup).toContain("UTC.");
  });

  it("reads an offset-less value as UTC, not local time", () => {
    const markup = renderToStaticMarkup(
      <FreshnessLine generatedAt="2026-09-01T00:30:00" />,
    );
    expect(markup).toContain("2026-09-01 00:30");
  });

  it("renders the unreadable-time fallback for unparseable input", () => {
    const markup = renderToStaticMarkup(
      <FreshnessLine generatedAt="not-a-timestamp" />,
    );
    expect(markup).toContain("data-freshness-line");
    expect(markup).toContain("unreadable time");
    expect(markup).toContain('&quot;not-a-timestamp&quot;');
  });
});
