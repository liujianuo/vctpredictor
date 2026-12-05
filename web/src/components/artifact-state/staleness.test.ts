// staleness.test.ts — P16 unit tests for the pure staleness logic
// (plan item 2). No DOM needed: every function is a pure function of its
// arguments, so the cutoff boundary and the banner wording are pinned here
// without rendering anything.

import { describe, expect, it } from "vitest";

import {
  STALE_AFTER_DAYS,
  isArtifactStale,
  staleBannerText,
} from "./staleness";

/** Milliseconds per day, mirroring the cutoff's unit. */
const MS_PER_DAY = 24 * 60 * 60 * 1000;

/** The offset-less dev-artifact `generated_at`, read as UTC. */
const GENERATED_AT = "2026-09-01T00:00:00";
/** The same instant expressed with an explicit Z, for expectations. */
const GENERATED_AT_MS = Date.parse("2026-09-01T00:00:00Z");

describe("isArtifactStale", () => {
  it("treats exactly 14 days as fresh (strict >)", () => {
    expect(
      isArtifactStale(GENERATED_AT, GENERATED_AT_MS + STALE_AFTER_DAYS * MS_PER_DAY),
    ).toBe(false);
  });

  it("treats 14 days plus one millisecond as stale", () => {
    expect(
      isArtifactStale(
        GENERATED_AT,
        GENERATED_AT_MS + STALE_AFTER_DAYS * MS_PER_DAY + 1,
      ),
    ).toBe(true);
  });

  it("treats a future generated_at as fresh (clock skew)", () => {
    expect(isArtifactStale(GENERATED_AT, GENERATED_AT_MS - 1000)).toBe(false);
  });

  it("treats unparseable input as stale", () => {
    expect(isArtifactStale("not-a-timestamp", GENERATED_AT_MS)).toBe(true);
  });
});

describe("staleBannerText", () => {
  it("uses the exact stale wording with the UTC date and a floored day count", () => {
    const nowMs = GENERATED_AT_MS + 15 * MS_PER_DAY;
    expect(staleBannerText(GENERATED_AT, nowMs)).toBe(
      "These predictions were generated on 2026-09-01 UTC, 15 days ago. " +
        "The automatic update may have stopped, so fixtures and forecasts " +
        "may be out of date.",
    );
  });

  it("shows the raw string when the generation time cannot be read", () => {
    const text = staleBannerText("not-a-timestamp", GENERATED_AT_MS);
    expect(text).toContain('"not-a-timestamp"');
    expect(text).toContain("generation time that could not be read");
  });

  it("rounds the day count down", () => {
    // 15 days + 23 hours floors to 15 days, not 16.
    const nowMs = GENERATED_AT_MS + 15 * MS_PER_DAY + 23 * 60 * 60 * 1000;
    expect(staleBannerText(GENERATED_AT, nowMs)).toContain("15 days ago");
  });

  it("reads an offset-less value as UTC, not local time", () => {
    // 00:30 sits near the UTC midnight boundary: a local-time reading in any
    // non-UTC zone would shift the calendar date and/or the floored day count,
    // so this exact-string assertion fails unless the parser used UTC.
    const nearMidnight = "2026-09-01T00:30:00";
    const utcMs = Date.parse("2026-09-01T00:30:00Z");
    expect(staleBannerText(nearMidnight, utcMs + 15 * MS_PER_DAY)).toBe(
      "These predictions were generated on 2026-09-01 UTC, 15 days ago. " +
        "The automatic update may have stopped, so fixtures and forecasts " +
        "may be out of date.",
    );
  });
});
