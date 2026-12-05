// @vitest-environment happy-dom
// StaleArtifactBanner.test.tsx — P16 DOM tests for the client-side stale
// banner (plan item 3).
//
// Environment note: same as the P10/P11 DOM tests — jsdom cannot boot inside
// vitest workers on this repo's WSL/drvfs filesystem, so these tests opt in
// with `// @vitest-environment happy-dom`.
//
// Time is controlled with `vi.useFakeTimers({ toFake: ["Date"] })` so the
// stale/fresh boundary never depends on the real wall clock (the committed
// dev artifact is already > 14 days old against the real date, which would
// make a real-clock test a time bomb).

import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { render } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";

import { StaleArtifactBanner } from "./StaleArtifactBanner";
import { staleBannerText } from "./staleness";

/** Milliseconds per day, for shifting the controlled clock. */
const MS_PER_DAY = 24 * 60 * 60 * 1000;

/** Offset-less dev-artifact `generated_at`, read as UTC. */
const GENERATED_AT = "2026-09-01T00:00:00";
/** The same instant expressed with an explicit Z, for expectations. */
const GENERATED_AT_MS = Date.parse("2026-09-01T00:00:00Z");

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
});

afterEach(() => {
  vi.useRealTimers();
});

describe("StaleArtifactBanner", () => {
  it("renders the banner with the exact stale wording and role=status", () => {
    const nowMs = GENERATED_AT_MS + 15 * MS_PER_DAY;
    vi.setSystemTime(nowMs);

    const { container } = render(
      <StaleArtifactBanner generatedAt={GENERATED_AT} />,
    );

    const banner = container.querySelector("[data-stale-artifact-banner]");
    expect(banner).not.toBeNull();
    expect(banner?.getAttribute("role")).toBe("status");
    expect(banner?.textContent).toBe(staleBannerText(GENERATED_AT, nowMs));
  });

  it("renders nothing for a fresh artifact", () => {
    const nowMs = GENERATED_AT_MS + 1 * MS_PER_DAY;
    vi.setSystemTime(nowMs);

    const { container } = render(
      <StaleArtifactBanner generatedAt={GENERATED_AT} />,
    );

    expect(container.querySelector("[data-stale-artifact-banner]")).toBeNull();
    expect(container.textContent).toBe("");
  });

  it("renders nothing in the server snapshot even when stale", () => {
    // The server snapshot is always false (decision D1), so the static-export
    // HTML never contains the banner no matter what the clock says.
    const nowMs = GENERATED_AT_MS + 15 * MS_PER_DAY;
    vi.setSystemTime(nowMs);

    const markup = renderToStaticMarkup(
      <StaleArtifactBanner generatedAt={GENERATED_AT} />,
    );

    expect(markup).not.toContain("data-stale-artifact-banner");
  });
});
